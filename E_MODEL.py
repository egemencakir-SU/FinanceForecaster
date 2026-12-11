style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
style4  = 'underline bold rgb(255,0,0) on rgb(255,255,0)'
##################################################################################
def sigmoid(x):  # Numerically stable sigmoid used by the custom focal objective.
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, -80.0, 80.0)  # Limits logits to prevent exponential overflow.
    return 1.0 / (1.0 + np.exp(-x))
##################################################################################
def focal_grad_hess(preds, labels, gamma=2.0, eps=1e-7):  # Computes focal-loss gradients and Hessians for second-order boosting.
    import numpy as np
    
    if gamma < 0.0: raise ValueError('gamma must be non-negative.')
    if eps <= 0.0: raise ValueError('eps must be positive.')

    preds  = np.asarray(preds, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    gamma  = np.float32(gamma)
    eps    = np.float32(eps)
    p      = sigmoid(preds)  # Converts raw margins into probabilities.
    p      = np.clip(p, eps, np.float32(1.0) - eps)
    sign   = np.float32(2.0) * labels - np.float32(1.0)
    pt     = np.where(labels == 1.0, p, 1.0 - p)  # Selects the probability assigned to the true class.
    qt     = 1.0 - pt
    log_pt = np.log(pt)

    dloss_dpt = (
        gamma
        * qt ** (gamma - 1.0)
        * log_pt
        - qt ** gamma / pt
    )

    d2loss_dpt2 = (
        -gamma
        * (gamma - 1.0)
        * qt ** (gamma - 2.0)
        * log_pt
        + 2.0
        * gamma
        * qt ** (gamma - 1.0)
        / pt
        + qt ** gamma
        / (pt * pt)
    )

    dpt  = sign * pt * qt
    d2pt = pt * qt * (1.0 - 2.0 * pt)
    grad = dloss_dpt * dpt
    hess = (d2loss_dpt2 * dpt * dpt + dloss_dpt * d2pt)
    hess = np.maximum(hess, eps)  # Keeps Hessians strictly positive for numerical stability.
    return (
        grad.astype(np.float32, copy=False),
        hess.astype(np.float32, copy=False),
    )
##################################################################################
def apply_focal_weights(grad, hess, weights):  # Applies per-sample weights to focal gradients and Hessians.
    import numpy as np
    
    if weights is None:
        return grad, hess

    weights = np.asarray(weights, dtype=np.float32).reshape(-1)

    if weights.size == 0:
        return grad, hess

    if weights.shape != grad.shape:
        raise ValueError(f'Weight shape {weights.shape} does not match gradient shape {grad.shape}.')
    if not np.all(np.isfinite(weights)): raise ValueError('Sample weights must be finite.')
    if np.any(weights < 0.0): raise ValueError('Sample weights must be non-negative.')

    grad = grad * weights  # Scales each sample's gradient contribution by its weight.
    hess = hess * weights  # Scales each sample's curvature contribution by its weight.

    return grad, hess
##################################################################################
def cus_focal_loss(gamma=2.0, eps=1e-7):  # Builds the custom focal objective callback.

    def objective(preds, dataset):
        labels     = dataset.get_label()
        weights    = dataset.get_weight()
        grad, hess = focal_grad_hess(preds=preds, labels=labels, gamma=gamma, eps=eps,)
        return apply_focal_weights(grad=grad, hess=hess, weights=weights,)

    return objective
##################################################################################
def cus_focal_metric(gamma=2.0, eps=1e-7):  # Builds the focal-loss validation metric callback.
    def metric(preds, dataset):
        import numpy as np
        y       = dataset.get_label()
        p       = sigmoid(preds)
        p       = np.clip(p, eps, 1.0 - eps)
        pt      = np.where(y == 1.0, p, 1.0 - p)
        losses  = -((1.0 - pt) ** gamma) * np.log(pt)
        weights = dataset.get_weight()

        if weights is not None and len(weights) > 0:
            weights = np.asarray(weights, dtype=np.float32,)
            metric_value = np.average(losses, weights=weights,)
        else: metric_value = np.mean(losses)

        return ('focal_loss', float(metric_value), False,)
        
        if weights is not None: value = np.average(losses, weights=weights)
        else: value = np.mean(losses)

        return 'focal_loss', float(value), False

    return metric
 ##################################################################################
def TRAIN_XGB(MODEL_NAME, X_DATA,Y_DATA,trn_idx,val_idx, W_DATA=[], CONTINUE = False, verbose = False):  # Trains XGBoost with focal loss and optional sample weighting.
    import gc
    import time
    import matplotlib.pyplot as plt
    import numpy             as np
    import xgboost           as xgb
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_XGB in E_MODEL.py function:'
    console.print(Text(msg0,style=style3))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    dtrn = xgb.DMatrix(data=Xtrn, label=Ytrn, weight=Wtrn,)  # Creates the weighted XGBoost training matrix.
    dval = xgb.DMatrix(data=Xval, label=Yval, weight=Wval,)

#   logloss  (maximize = False) Default & good general-purpose
#   error    (maximize = False) Use if accuracy is your goal incorrect_predictions/number_of_predictions
#   auc      (maximize = True ) Excellent when classes are imbalanced
#   aucpr    (maximize = True ) Better than AUC when positive class is rare
    callbacks    = [xgb.callback.EarlyStopping(
                        rounds      = 500,
                        save_best   = True,     # save model at best score
                        maximize    = False,    # False for loss, True if metric increases
                        data_name   = 'val',    # name used in eval list
                        metric_name = 'logloss',# followed metric
                        min_delta   = 5e-4),]
    evals_result = {}

    booster         = None
    num_boost_round = 5000
    verbose_eval    = 100 if verbose else False

    import json
    with open('../HYPER/XGB_params.csv', 'r') as f: params = json.load(f)
    params['scale_pos_weight'] = 1.0
    params['objective']        = 'binary:logistic'
    
    if CONTINUE:
        booster = xgb.Booster()
        booster.load_model(MODEL_NAME)
        num_boost_round = 500
        verbose_eval    = 10

    xgb_model = xgb.train(
        params          = params,
        dtrain          = dtrn,
        num_boost_round = num_boost_round,
        evals           = [(dtrn, 'trn'), (dval, 'val')],
        evals_result    = evals_result,
        obj             = cus_focal_loss(gamma=2.0,),  # Overrides the default objective with custom focal-loss derivatives.
        xgb_model       = booster,
        callbacks       = callbacks,
        verbose_eval    = 200,)

    xgb_model.save_model(MODEL_NAME)  # Persists the trained XGBoost model.
    del xgb_model
    gc.collect()
    if verbose == True:
        import E_MODEL_HYP
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='XGB',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='XGB',INFO='VAL')
            
        metrics     = evals_result['trn'].keys()
        num_metrics = len(metrics)
        fig = plt.figure(figsize=(14, 10))
        for i, metric in enumerate(metrics, 1):
            plt.subplot(num_metrics, 1, i)
            plt.plot(evals_result['trn'][metric], label='train', linewidth=1.8)
            plt.plot(evals_result['val'][metric], label='validation', linestyle='--', linewidth=1.8)
            plt.title(f'{metric} per Boosting Round')
            plt.xlabel('Boosting Round')
            plt.ylabel(metric)
            plt.legend()
            plt.grid(True)
            
        fig.tight_layout()
#       fig.savefig(MODEL_NAME, dpi=150, bbox_inches='tight')
#       plt.close(fig)
        fig.show()
#       fig.canvas.draw_idle()
#       fig.canvas.flush_events()
    del dtrn, dval
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del booster
    del callbacks, evals_result
    del params
    gc.collect()
##################################################################################
def TRAIN_CAT(MODEL_NAME,X_DATA,Y_DATA,trn_idx,val_idx, W_DATA=[], CONTINUE=False, verbose = False):  # Trains CatBoost with focal loss and optional sample weighting.
    import gc
    import time
    import matplotlib.pyplot as plt
    import numpy             as np
    from catboost     import CatBoostClassifier, Pool
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_CAT in E_MODEL.py function:'
    console.print(Text(msg0,style=style3))
 
    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    trn_pool = Pool(data = Xtrn, label = Ytrn, weight = Wtrn,)  # Creates the weighted CatBoost training pool.
    val_pool = Pool(data = Xval, label = Yval, weight = Wval,)

    import json
    with open('../HYPER/CAT_params.csv', 'r') as f: params = json.load(f)
    params['loss_function']       = ('Focal:focal_alpha=0.5;focal_gamma=2.0')
    params['eval_metric']         = params['loss_function']
    params['allow_writing_files'] = False
    params['save_snapshot']       = False # to disaple catboost_info folder
    params['auto_class_weights']  = "None"
    params.pop('class_weights'   , None)
    params.pop('scale_pos_weight', None)

    saved_model = None
    if CONTINUE:
        saved_model = CatBoostClassifier()
        saved_model.load_model(MODEL_NAME)
        params['iterations'] = 500

    model = CatBoostClassifier(**params)
    model.fit(trn_pool, eval_set=val_pool, init_model=saved_model)  # Fits with validation monitoring and optional continuation.

    evals_result = model.get_evals_result()
#   best_it = int(np.argmin(evals_result['validation']['Logloss']))
    best_it = model.get_best_iteration()
    best_scores = model.get_best_score()
    val_scores = best_scores.get('validation', {})

    msg1 = f'\t Best iteration (0-based): {best_it} => trees: {best_it+1}'
    msg2 = f'\t Best validation Logloss : {val_scores.get("Logloss", "NA")}'
    msg3 = f'\t Best validation AUC     : {val_scores.get("AUC", "NA")}'
    console.print(Text(msg1, style=style2))
    console.print(Text(msg2, style=style2))
    console.print(Text(msg3, style=style2))

#   model.shrink(best_it + 1)          # shrink to best iteration
    model.save_model(MODEL_NAME)
    if verbose == True:
        import E_MODEL_HYP
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='CAT',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='CAT',INFO='VAL')
          
        metrics     = evals_result['learn'].keys()
        num_metrics = len(metrics)
        fig = plt.figure(figsize=(14, 10))
        for i, metric in enumerate(metrics, 1):
            plt.subplot(num_metrics, 1, i)
            plt.plot(evals_result['learn'][metric], label='train', linewidth=1.8)
            plt.plot(evals_result['validation'][metric], label='validation', linestyle='--', linewidth=1.8)
            plt.title(f'{metric} per Boosting Round')
            plt.xlabel('Boosting Round')
            plt.ylabel(metric)
            plt.legend()
            plt.grid(True)
            
#       fig.tight_layout()
#       fig.savefig(MODEL_NAME, dpi=150, bbox_inches='tight')
#       plt.close(fig)
        fig.show()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        
    del model
    del saved_model
    del trn_pool, val_pool
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del evals_result
    del best_scores, val_scores
    del params
    gc.collect()
##################################################################################
def TRAIN_LGB(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx, W_DATA=[], CONTINUE=False, verbose=False):  # Trains LightGBM with the custom focal objective.
    import gc
    import gc
    import time
    import joblib
    import matplotlib.pyplot as plt
    import numpy             as np
    import lightgbm         as lgb
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg     = '\nfrom TRAIN_LGB in E_MODEL.py function:'
    console.print(Text(msg, style=style3))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    trn_set = lgb.Dataset(Xtrn, label=Ytrn, weight=Wtrn)
    val_set = lgb.Dataset(Xval, label=Yval, weight=Wval, reference=trn_set,)
    
    import json
    with open('../HYPER/LGB_params.csv', 'r') as f: params = json.load(f)

    params['objective'] = cus_focal_loss(gamma=2.0,)
#    params['metric'] = ['auc']
    params['metric'] = 'None'
    params.pop('scale_pos_weight', None)

    evals_result = {}
    callbacks    = [
        lgb.early_stopping(stopping_rounds=500, first_metric_only=True),
        lgb.record_evaluation(evals_result),
        lgb.log_evaluation(period=100)
    ]

    saved_model = None
    num_boost_round = 5000
                
    if CONTINUE:
        saved_model = lgb.Booster(model_file=MODEL_NAME)
        num_boost_round = 200

    lgb_model = lgb.train(
            params          = params,
            train_set       = trn_set,
            num_boost_round = num_boost_round,
            valid_sets      = [trn_set, val_set],
            valid_names     = ['trn', 'val'],
            init_model      = saved_model,
            feval           = cus_focal_metric(gamma=2.0,),  # Evaluates focal loss on the validation set.
            callbacks       = callbacks)
            
    lgb_model.save_model(MODEL_NAME)

    if verbose == True:
        import E_MODEL_HYP
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='LGB',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='LGB',INFO='VAL')

        metrics = evals_result['trn'].keys()
        num_metrics = len(metrics)
        fig = plt.figure(figsize=(14, 10))

        for i, metric in enumerate(metrics, 1):
            plt.subplot(num_metrics, 1, i)
            plt.plot(evals_result['trn'][metric], label='train', linewidth=1.8)
            plt.plot(evals_result['val'][metric], label='validation', linestyle='--', linewidth=1.8)
            plt.title(f'{metric} per Boosting Round')
            plt.xlabel('Boosting Round')
            plt.ylabel(metric)
            plt.legend()
            plt.grid(True)

#       fig.tight_layout()
#       fig.savefig(MODEL_NAME, dpi=150, bbox_inches='tight')
#       plt.close(fig)
        fig.show()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    del lgb_model
    del saved_model
    del trn_set, val_set
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del callbacks, evals_result
    del params
    if verbose == True: plt.close(fig)
    gc.collect()
##################################################################################
def TRAIN_RFT(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx, W_DATA=[], CONTINUE=False, verbose=False):  # Trains or extends the Random Forest classifier.
    import gc
    import time
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from rich.console     import Console
    from rich.text        import Text
    console = Console()
    msg0    = '\nfrom TRAIN_RFT in E_MODEL.py function:'
    console.print(Text(msg0, style=style3))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    import json
    with open('../HYPER/RFT_params.csv', 'r') as f: params = json.load(f)

    rft_verbose = 1 if verbose else 0
    
    if CONTINUE:
        extra_estimators = 200
        model = joblib.load(MODEL_NAME)
        model.set_params(n_estimators=model.n_estimators + extra_estimators,
            class_weight        = None,
            n_jobs              = -1,
            verbose             = rft_verbose,
            warm_start          = True,)

    else:
        model = RandomForestClassifier(
            n_estimators        = params['n_estimators'],
            criterion           = params['criterion'],
            max_depth           = params['max_depth'],
            min_samples_split   = params['min_samples_split'],
            min_samples_leaf    = params['min_samples_leaf'],
            max_features        = params['max_features'],
            bootstrap           = params['bootstrap'],
            class_weight        = None,
            n_jobs              = -1,
            random_state        = int(time.time() * 1000) % 2**32,
            verbose             = rft_verbose,
            warm_start          = True,)


    model.fit(Xtrn, Ytrn, sample_weight=Wtrn)  # Fits the model using the selected sample-weight vector.
    joblib.dump(model, MODEL_NAME)

    if verbose == True:
        import E_MODEL_HYP
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='RFT',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='RFT',INFO='VAL')
    del model
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del params
    gc.collect()
##################################################################################
def TRAIN_ADA(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx, W_DATA=[], verbose=False):  # Trains AdaBoost with a decision-tree base estimator.
    import gc
    import time
    import joblib
    import sys
    import matplotlib.pyplot as plt
    import numpy             as np
    from sklearn.tree     import DecisionTreeClassifier
    from sklearn.ensemble import AdaBoostClassifier
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_ADA in E_MODEL.py function:'
    console.print(Text(msg0, style=style3))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    seed = int(time.time() * 1000) % 2**32
    import json
    with open('../HYPER/DTR_params.csv', 'r') as f: params = json.load(f)
    param_DTR = params
    param_DTR['class_weight'] = None
    with open('../HYPER/ADA_params.csv', 'r') as f: params = json.load(f)
    param_ADA = params
    
    base_tree = DecisionTreeClassifier(**param_DTR,random_state=seed)  # Builds the weak learner from the tuned decision-tree parameters.
    model     = AdaBoostClassifier(**param_ADA, estimator = base_tree, random_state = seed)

    model.fit(Xtrn, Ytrn, sample_weight=Wtrn)  # Fits the model using the selected sample-weight vector.
    joblib.dump(model, MODEL_NAME)

    if verbose == True:
        import E_MODEL_HYP
        from sklearn.metrics import balanced_accuracy_score
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='ADA',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='ADA',INFO='VAL')

        trn_err = []
        val_err = []

        for pred in model.staged_predict(Xtrn):
            trn_err.append(1.0 - balanced_accuracy_score(Ytrn, pred, sample_weight=Wtrn))

        for pred in model.staged_predict(Xval):
            val_err.append(1.0 - balanced_accuracy_score(Yval, pred, sample_weight=Wval))

        fig = plt.figure(figsize=(14, 6))
        plt.plot(trn_err, label='train error', linewidth=1.8)
        plt.plot(val_err, label='validation error', linestyle='--', linewidth=1.8)
        plt.title('AdaBoost error per estimator')
        plt.xlabel('Estimator')
        plt.ylabel('Error')
        plt.legend()
        plt.grid(True)
        fig.tight_layout()
        fig.show()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
    del model
    del base_tree
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del param_DTR, param_ADA
    del params
    gc.collect()
##################################################################################
def TRAIN_DTR(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx, W_DATA=[], verbose=False):  # Trains the sklearn decision-tree baseline.
    import gc
    import time
    import joblib
    import sys
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_DTR in E_MODEL.py function:'
    console.print(Text(msg0, style=style3))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses external sample weights when a complete weight vector is supplied.
    Xtrn  = X_DATA[trn_idx]
    Ytrn  = Y_DATA[trn_idx]
    Xval  = X_DATA[val_idx]
    Yval  = Y_DATA[val_idx]

    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)

    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
        
    w0 = float((n0 + n1) / (2.0 * n0))
    w1 = float((n0 + n1) / (2.0 * n1))
    class_weights = {0: w0, 1: w1}

    if use_W:
        Wtrn = np.asarray(W_DATA[trn_idx], dtype=np.float32)
        Wval = np.asarray(W_DATA[val_idx], dtype=np.float32)
    else:
        Wtrn = np.where(Ytrn == 0, w0, w1).astype(np.float32)
        Wval = np.where(Yval == 0, w0, w1).astype(np.float32)
    ##################################################################################
    import json
    with open('../HYPER/DTR_params.csv', 'r') as f: params = json.load(f)
    params['class_weight'] = None
    
    model = DecisionTreeClassifier(
            criterion           = params['criterion'],
            splitter            = params['splitter'],
            max_depth           = params['max_depth'],
            min_samples_split   = params['min_samples_split'],
            min_samples_leaf    = params['min_samples_leaf'],
            max_features        = params['max_features'],
            class_weight        = None,
            ccp_alpha           = params['ccp_alpha'],
            random_state        = int(time.time() * 1000) % 2**32
    )

    model.fit(Xtrn, Ytrn, sample_weight=Wtrn)  # Fits the model using the selected sample-weight vector.
    joblib.dump(model, MODEL_NAME)

    if verbose == True:
        import E_MODEL_HYP
        msg = f'\t Metrics just after model training'
        console.print(Text(msg, style=style2))
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xtrn, Ytrn, MODEL_NAME, MODE='DTR',INFO='TRN')
        E_MODEL_HYP.PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE='DTR',INFO='VAL')
    del model
    del Xtrn, Ytrn, Xval, Yval
    del Wtrn, Wval
    del params
    gc.collect()
##################################################################################
# CUSTOM DECISION TREE (cDTR) CLASSIFICATION THROUGH THE C++ PORT
def TRAIN_CDTR(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx, ASSET, verbose=False):  # Trains the custom C++ decision-tree ensemble through ctypes.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_DATA
    import gc
    import ctypes
    import platform
    import numpy as np
    from pathlib import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_CDTR in E_MODEL.py function:'
    console.print(Text(msg0,style=style3))
    
    NUM_ROWS   = len(X_DATA)
    run_idx    = np.sort(np.concatenate((trn_idx,val_idx)))
    tst_idx    = np.setdiff1d(np.arange(NUM_ROWS), run_idx, assume_unique=True)  # Derives the untouched test indices from rows outside train and validation.
    nTST       = len(tst_idx)
    nVAL       = len(val_idx)
    nBASE_nTRN = len(trn_idx)
    
    nBASE_COLS = X_DATA.shape[1]*0+128
    
    print(NUM_ROWS)
    ASSET = E_DATA.LOAD_ASSET(C.D_file)
    ASSET = ASSET.tail(NUM_ROWS) # # ASSET.tail(nTST) = ASSET.iloc[-N:]

    P_all = ASSET.Close.to_numpy(dtype=np.float64)
    P_val = np.ascontiguousarray(P_all[val_idx] , dtype=np.float64).ravel()
    P_tst = np.ascontiguousarray(P_all[tst_idx] , dtype=np.float64).ravel()
    
    Y_val = np.ascontiguousarray(Y_DATA[val_idx], dtype=np.int32).ravel()
    Y_tst = np.ascontiguousarray(Y_DATA[tst_idx], dtype=np.int32).ravel()
        
        
    base_dir = Path(__file__).resolve().parent
    os_name = platform.system()

    if   os_name == "Windows": library_path = base_dir / "E_TRR.dll"
    elif os_name == "Linux"  : library_path = base_dir / "libS_TRR.so"
    elif os_name == "Darwin" : library_path = base_dir / "libE_TRR.dylib"
    else: raise OSError(f"Unsupported System: {os_name}")

    if not library_path.exists(): raise FileNotFoundError(f"lib not found: {library_path}")

    lib = ctypes.CDLL(str(library_path))  # Loads the compiled custom decision-tree shared library.
#    lib = ctypes.CDLL('./libE_TRR.dylib')
    lib.DTR_fit_save.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
            
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'),
                    
        np.ctypeslib.ndpointer(dtype=np.int32,   ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.int32,   ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.int32,   ndim=1, flags='C_CONTIGUOUS'),

        ctypes.c_double,
            
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
            
        ctypes.c_char_p,
    ]
    lib.DTR_fit_save.restype = None
    
    TxnFees = 0.00036  # Transaction-cost assumption passed to the custom tree trainer.

    nNod  = 10
    nTREE = 5  # Number of trees used by the custom decision-tree ensemble.
    nTRN  = nBASE_nTRN // 5
    nCOL  = nBASE_COLS // 5
    
    assert nTRN <= len(trn_idx)
    assert nCOL <= nBASE_COLS
    assert nTRN > 0
    assert nCOL > 0
    dir_DTR = Path('DTR')
    dir_DTR = MODEL_NAME.parent / "DTR"
    dir_DTR = C.mode_path / 'DTR'
    dir_DTR.mkdir(parents=True, exist_ok=True)
    MODEL_NAME_aux  = dir_DTR   / f'DTR_MODEL_used_cols.csv'
    used_cols = []
    used_rows = []
    rng       = np.random.default_rng(42)  # Uses a fixed seed for reproducible feature and row subsampling.
    for i in range(nTREE):
        
        cols_to_use = np.sort(rng.choice(nBASE_COLS, size=nCOL, replace=False))  # Samples a unique feature subset for the current tree.
        used_cols.append(cols_to_use.copy())
   
 #       rows_to_use = np.sort(rng.choice(nBASE_nTRN, size=nTRN, replace=False))
 #       used_rows.append(rows_to_use.copy())
 #       aux_idx = trn_idx.copy()
 #       aux_idx = aux_idx[rows_to_use]
        
        if nTRN > nBASE_nTRN: raise ValueError('nTRN cannot be larger than nBASE_nTRN')
        start_idx = rng.integers(0, nBASE_nTRN - nTRN + 1)
        aux_idx = trn_idx[start_idx : start_idx + nTRN]  # Selects a contiguous training subset for the current tree.

        
        P_trn = np.ascontiguousarray(P_all[aux_idx], dtype=np.float64).ravel()
        Y_trn = np.ascontiguousarray(Y_DATA[aux_idx], dtype=np.int32).ravel()

        X_trn = np.ascontiguousarray(X_DATA[np.ix_(aux_idx, cols_to_use)], dtype=np.float64).ravel()
        X_val = np.ascontiguousarray(X_DATA[np.ix_(val_idx, cols_to_use)], dtype=np.float64).ravel()
        X_tst = np.ascontiguousarray(X_DATA[np.ix_(tst_idx, cols_to_use)], dtype=np.float64).ravel()
        
        MODEL_i  = dir_DTR   / f'DTR_MODEL_{i}.csv'
        filename = f'{dir_DTR}/DTR_MODEL_{i}.csv'.encode('utf-8')
        lib.DTR_fit_save(P_trn, P_val, P_tst,
                         X_trn, X_val, X_tst,
                         Y_trn, Y_val, Y_tst,
                         TxnFees, nTRN, nVAL, nTST, nCOL, nNod, filename)
        del P_trn, Y_trn
        del X_trn, X_val, X_tst

    np.savetxt(MODEL_NAME_aux, np.array(used_cols, dtype=np.int32), fmt='%d', delimiter='\t')
    np.savetxt(MODEL_NAME    , np.array(used_cols, dtype=np.int32), fmt='%d', delimiter='\t')
    # Alternative custom decision-tree implementation using the Python port.
    if False:
        import E_TRR
        TREE       = E_TRR.cDTR_Classifier(nNod=10)
        TREE.fit(X_DATA[trn_idx], Y_DATA[trn_idx])
        TREE.INFO()
        preds      = TREE.predict(X=X_DATA)
        probs      = preds.copy()
        TREE.save('DTR_NODEL.csv')

    # Reload and evaluate the saved custom decision-tree ensemble.
    import E_TRR
    

    used_cols = np.loadtxt(MODEL_NAME_aux, dtype=np.int32, delimiter='\t')
    used_cols = np.atleast_2d(used_cols).astype(np.int32)
    nTREE     = used_cols.shape[0]
    preds_TMP = np.empty((X_DATA.shape[0], nTREE), dtype=np.float64)

    for i in range(nTREE):
        MODEL_i         = dir_DTR   / f'DTR_MODEL_{i}.csv'
        cols_to_use     = np.asarray(used_cols[i], dtype=np.int32).ravel()
        Xi              = np.ascontiguousarray(X_DATA[:, cols_to_use], dtype=np.float64)
        TREE            = E_TRR.cDTR_Classifier.load(MODEL_i)  # Reloads each saved custom tree for ensemble prediction.
        preds_TMP[:, i] = TREE.predict(X=Xi)
        del Xi
        del TREE

    probs = preds_TMP.mean(axis=1)  # Averages tree outputs to obtain the ensemble probability estimate.
    preds = (probs >= 0.5).astype(np.int8)
    
#   TREE.INFO()
#   from E_TRR_visualize import visualize_tree, calc_depth
#   calc_depth(TREE)
#   visualize_tree(TREE, node_w=0.4, node_h=0.6, figsize=(16, 12), precision=2, save_file='tree.png')
    del P_all, P_val, P_tst
    del Y_val, Y_tst
    del used_cols, cols_to_use
    del preds_TMP
    del probs, preds
    del lib
    gc.collect()
##################################################################################
def TRAIN_LVQ(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx,verbose=False):  # Routes training to the custom PyTorch LVQ implementation.
    import E_LVQ
    import E_MODEL_AUX
    import gc
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_LVQ function in E_MODEL.py:'
    console.print(Text(msg0,style=style3))
 
#    TYPES = ['_lvq1', '_lvq21', '_lvq3', '_glvq', '_grlvq', '_gmlvq', '_lgmlvq', '_rslvq']
    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)
    TYPES = [SUBTYPE]
    for type in TYPES:
#       _MODEL_NAME = MODEL_NAME.with_name(MODEL_NAME.stem + type + MODEL_NAME.suffix)
        _MODEL_NAME = MODEL_NAME
        E_LVQ.LVQ_MODEL(_MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx,
            proto_per_class = 32,
            epochs          = 256,
            batch_size      = 1024*16,
            lr              = 0.01,
            window          = 0.25, # lvq21 lvq3
            eps_lvq3        = 0.05, # lvq3
            beta_glvq       = 2.0,
            p_dim           = 8,     # projection dim for (L) in gmlvq/lgmlvq
            lr_metric       = None,   # grlvq gmlvq lgmlvq if None, use lr
            rslvq_tau       = 1.0,    # temperature for soft assignment
            seed            = 42, device=None)
##################################################################################
def TRAIN_RBF(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx,verbose=False):  # Routes training to the dedicated RBF implementation.
    import E_RBF
    import gc
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_RBF function in E_MODEL.py:'
    console.print(Text(msg0,style=style3))
    
    E_RBF.RBF_MODEL(MODEL_NAME, X_DATA, Y_DATA, trn_idx, val_idx,
              num_centers=256, batch_size=2048, epochs=1000, lr=1e-3, l2=1e-6,)
##################################################################################
def bytes_to_gib(nbytes): return nbytes / (1024 ** 3)
##################################################################################
def estimate_MEMORY(X_DATA, Y_DATA, trn_idx, val_idx, nBATCH=8,  # Estimates memory required by the original TensorFlow data pipeline.
                               safety_factor=1.10, batch_factor=8.0):
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom estimate_MEMORY function in E_MODEL.py:'
    console.print(Text(msg0,style=style3))
    
    nDIM1 = int(X_DATA.shape[0])
    nTRN  = int(len(trn_idx))
    nVAL  = int(len(val_idx))

    x_itemsize = np.dtype(np.float32).itemsize
    x_sample_bytes = int(np.prod(X_DATA.shape[1:])) * x_itemsize

    if hasattr(Y_DATA, 'shape') and len(np.shape(Y_DATA)) > 1:
        y_sample_bytes = int(np.prod(np.shape(Y_DATA)[1:])) * np.dtype(np.float32).itemsize
    else:
        y_sample_bytes = np.dtype(np.float32).itemsize

    x_all  = nDIM1 * x_sample_bytes
    x_trn  = nTRN  * x_sample_bytes
    x_val  = nVAL  * x_sample_bytes
    y_all  = nDIM1 * y_sample_bytes
    y_trn  = nTRN  * y_sample_bytes
    y_val  = nVAL  * y_sample_bytes

    shuffle_buf = min(nTRN, 65536)  # Caps the shuffle buffer to limit additional memory usage.
    x_shuffle = shuffle_buf * x_sample_bytes
    y_shuffle = shuffle_buf * y_sample_bytes

    # Approximate batch-time working memory used by the TensorFlow input pipeline.
    batch_x = nBATCH * x_sample_bytes
    batch_y = nBATCH * y_sample_bytes
    batch_runtime = int((batch_x + batch_y) * batch_factor)

    est = (x_all + y_all +       # master arrays
            x_trn + y_trn +       # split train copies
            x_val + y_val +       # split val copies
            x_trn + y_trn +       # train cache
            x_val + y_val +       # val cache
            x_shuffle + y_shuffle +  # shuffle buffer
            batch_runtime)            # training-time batch working set
    return bytes_to_gib(int(est * safety_factor))
##################################################################################
def LOSS_TYPE(loss_type, y_train, logits=False):  # Maps the selected loss identifier to a Keras loss function.
    import E_LOSS
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.losses import BinaryCrossentropy
    from tensorflow.keras.losses import BinaryFocalCrossentropy

    y_train = np.asarray(y_train).reshape(-1)
    if y_train.size == 0: raise ValueError('y_train is empty')

    p1 = float(np.mean(y_train == 1))  # Measures the positive-class proportion in the training subset.
    p0 = 1.0 - p1
    if p0 <= 0.0 or p1 <= 0.0: raise ValueError(f'Both classes must exist in y_train: p0={p0:.6f}, p1={p1:.6f}')
    w0 = 0.5 / p0  # Computes the inverse-frequency weight for class 0.
    w1 = 0.5 / p1  # Computes the inverse-frequency weight for class 1.

    loss_type = loss_type.strip().lower()
    match loss_type:
        case 'foc'   : return BinaryFocalCrossentropy(from_logits=logits,label_smoothing=0.00, gamma=2.0,apply_class_balancing=False,)
        case 'foc_b' : return BinaryFocalCrossentropy(from_logits=logits,label_smoothing=0.00, gamma=2.0,apply_class_balancing=True ,alpha=p0)
        case 'bce'   : return BinaryCrossentropy     (from_logits=logits,label_smoothing=0.00,)
        case 'bce_s' : return BinaryCrossentropy     (from_logits=logits,label_smoothing=0.05,)
        case 'bce_w' : return E_LOSS.weighted_binary_crossentropy(pos_weight=w1, neg_weight=w0,)
        case 'bce_wb': return E_LOSS.weighted_bce_with_balance   (pos_weight=w1, neg_weight=w0, lambda_balance=0.5, target_pos_rate=p1,)
        case 'bce_m' : return E_LOSS.margin_bce_loss             (margin=0.10, lambda_margin=1.0,)
        case 'bce_pb': return E_LOSS.bce_with_prediction_balance (lambda_balance=0.5, target_pos_rate=p1,)
        case _:
            valid = ('bce, bce_s, bce_w, bce_wb, bce_m, bce_pb, foc, foc_b')
            raise ValueError(f'Unknown loss_type={loss_type!r}. Expected one of: {valid}')
##################################################################################
def build_model_keras(MODEL_NAME, nDIM2, nDIM3, nDIM4, y_train, steps_per_epoch=64,BASE=False, CONTINUE = False):  # Builds or reloads the neural architecture encoded by the model filename.
    import E_MODEL_AUX
    import E_MODEL_TF
    import sys
    import os
    import numpy      as np
    import tensorflow as tf
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom build_model_keras function in E_MODEL.py:'
    console.print(Text(msg0,style=style3))

    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)
    conf_name = f'_U{int(USE)}_TIP{int(TIP)}_{NORM}'
    #-------------------------------------------------------------------------
    L_TIP = 2  # Selects the active neural-network loss configuration.
    if L_TIP == 1: loss_fn = LOSS_TYPE(loss_type='foc_b', y_train=y_train, logits=False,)
    if L_TIP == 2: loss_fn = LOSS_TYPE(loss_type='foc'  , y_train=y_train, logits=False,)
    if L_TIP == 3: loss_fn = LOSS_TYPE(loss_type='bce'  , y_train=y_train, logits=False,)
    if L_TIP == 4: loss_fn = LOSS_TYPE(loss_type='bce_m', y_train=y_train, logits=False,)
    optimizer_idx = 11 if CONTINUE else 4  # Uses a different optimizer configuration when resuming training.
    #-------------------------------------------------------------------------
    if CONTINUE:
        model = tf.keras.models.load_model(MODEL_NAME,compile=False,custom_objects={'F1': E_MODEL_TF.F1,
                'LastTimestep'       : E_MODEL_TF.LastTimestep,
                'Custom>LastTimestep': E_MODEL_TF.LastTimestep,})
        console.print(Text(f'\t {MODEL_NAME} loaded',style=style4))
    else:
        if   MODE == 'DEEP'  : model = E_MODEL_TF.MODEL_DEEP  (nDIM2, nDIM3, act='swish', norm=NORM)
        elif MODE == 'GRU'   : model = E_MODEL_TF.MODEL_GRU   (nDIM2, nDIM3, act='swish', norm=NORM)
        elif MODE == 'LSTM'  : model = E_MODEL_TF.MODEL_LSTM_0(nDIM2, nDIM3, act='swish', norm=NORM) # LSTM_0 LSTM_1 LSTM_2
        elif MODE == 'TCN'   : model = E_MODEL_TF.MODEL_TCN   (nDIM2, nDIM3, act='swish', norm=NORM)
        elif MODE == 'TRANS' : model = E_MODEL_TF.MODEL_TRANS (nDIM2, nDIM3, nDIM4, act='swish', norm=NORM)
        elif MODE == 'CNN'   : model = E_MODEL_TF.MODEL_CNN_0 (nDIM2, nDIM3, nDIM4, act='swish', norm=NORM) # CNN_0 CNN_1
        elif MODE == 'RES'   : model = E_MODEL_TF.MODEL_RES   (nDIM2, nDIM3, nDIM4, act='swish', norm=NORM)
        elif MODE == 'RES_18': model = E_MODEL_TF.MODEL_RES18 (nDIM2, nDIM3, nDIM4, act='swish', norm=NORM)
        elif MODE == 'VGG'   : model = E_MODEL_TF.MODEL_VGG   (nDIM2, nDIM3, nDIM4, act='swish', norm=NORM)
        else: sys.exit('ValueError: 'f'Unknown MODE: {MODE}')
    #-------------------------------------------------------------------------
    if BASE == True:
        ASSET_NAME = os.path.join(base_path, 'DATA_TIME.csv')
        ASSET      = E_DATA.LOAD_ASSET (ASSET_NAME)
        tmp        = ASSET['Close'] .to_numpy()
        tmp1       = tmp[trn_idx]
        tmp2       = tmp[val_idx]
        TRN_price  = tmp1[np.arange(0, nTRN, nBATCH)]
        VAL_price  = tmp2[np.arange(0, nVAL, nBATCH)]
        model      = E_MODEL_TF.TradingModel(model, TRN_price, VAL_price, trn_step = trn_step, val_step = val_step)  # Wraps the base network with the custom trading-aware model when BASE mode is enabled.
    #-------------------------------------------------------------------------
    model.compile(run_eagerly=False, steps_per_execution=1,  # Compiles the selected network for TensorFlow graph execution.
        optimizer        = E_MODEL_TF.OPT_TYPE(idx=optimizer_idx, steps_per_epoch = steps_per_epoch),
        weighted_metrics = [tf.keras.metrics.BinaryAccuracy(name='w_acc')],
        metrics          = [tf.keras.metrics.BinaryAccuracy(name='acc')],
#       metrics          = [tf.keras.metrics.BinaryAccuracy(name='acc'),
#       tf.keras.metrics.Precision(name='prec'),
#       tf.keras.metrics.Recall(name='rec'), E_MODEL_TF.F1(name='f1')]),
        loss      = loss_fn)

    print()
    model.summary()
    print()
    return model
##################################################################################
def TRAIN_KER(MODEL_NAME,X_DATA,Y_DATA,trn_idx,val_idx, W_DATA=[], R_DATA=[], epochs = 100, nBATCH = 512, SHUFFLE=True, CONTINUE = False, mem_threshold_gb=25.0):  # Runs the shared Keras training pipeline for all neural model families.
    import E_CONFIG
    E_CONFIG.CONFIG_TF(42)  # Initializes TensorFlow threading, GPU memory handling, and reproducibility settings.
  
    import E_MODEL_AUX
    import E_MODEL_TF
    import sys
    import os
    import gc
    import math
    import numpy      as np
    import tensorflow as tf
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TRAIN_KER in E_MODEL.py function:'
    console.print(Text(msg0,style=style3))

    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)
    conf_name = f'_U{int(USE)}_TIP{int(TIP)}_{NORM}'

    DIM   = X_DATA.ndim
    nDIM3 = 1
    nDIM4 = 1
    if   DIM == 2:
        nDIM1  = X_DATA.shape[0]
        nDIM2  = X_DATA.shape[1]
        nDIM3  = None
        nDIM4  = None
        X_DATA = X_DATA[..., None]  # Adds a singleton channel dimension for flat 2D inputs.
    elif DIM == 3:
        nDIM1  = X_DATA.shape[0]
        nDIM2  = X_DATA.shape[1]
        nDIM3  = X_DATA.shape[2]
        nDIM4  = None
    elif DIM == 4:
        nDIM1  = X_DATA.shape[0]
        nDIM2  = X_DATA.shape[1]
        nDIM3  = X_DATA.shape[2]
        nDIM4  = X_DATA.shape[3]
    else:
        msg1    = f'Input dimension error'
        console.print(Text(msg1,style=style1))
        sys.exit()
        
    msg2    = f'\t nDIM1: {nDIM1}'
    msg3    = f'\t nDIM2: {nDIM2:}'
    msg4    = f'\t nDIM3: {nDIM3}'
    msg5    = f'\t nDIM4: {nDIM4}'
    console.print(Text(msg2,style=style2))
    console.print(Text(msg3,style=style2))
    console.print(Text(msg4,style=style2))
    console.print(Text(msg5,style=style2))
    
    nBATCH    = 256 ##########################################
    if MODE in {'DEEP','LSTM', 'RES'}: nBATCH = 512
    if USE > 3: nBATCH = 256
    nTRN      = len(trn_idx)
    nVAL      = len(val_idx)
    trn_step  = nTRN // nBATCH  # Defines the number of complete training batches per epoch.
#    val_step  = nVAL // nBATCH
    val_step = math.ceil(nVAL / nBATCH)  # Includes the final partial validation batch.
    BASE  = False
    model = build_model_keras(MODEL_NAME=MODEL_NAME, nDIM2=nDIM2, nDIM3=nDIM3, nDIM4=nDIM4, y_train=Y_DATA[trn_idx], steps_per_epoch=trn_step, BASE = BASE, CONTINUE=CONTINUE)
    callbacks = E_MODEL_TF.CALL_BACKS(base_path,MODE,conf_name)  # Creates checkpointing and early-stopping callbacks.
    
    est_gib   = estimate_MEMORY(X_DATA, Y_DATA, trn_idx, val_idx, nBATCH=nBATCH, safety_factor=1.10, batch_factor=8.0)
    use_org   = est_gib <= mem_threshold_gb
    use_org =True
    msg6    = f'\t Estimated original-flow memory: {est_gib:.2f} GiB'
    msg7    = f'\t Memory threshold: {mem_threshold_gb:.2f} GiB'
    msg8    = f'\t Mode: ORIGINAL tf.data flow' if use_org else f'LOW-MEM indexed Sequence flow'
    console.print(Text(msg6,style=style2))
    console.print(Text(msg7,style=style2))
    console.print(Text(msg8,style=style2))

    if R_DATA is None: R_DATA = []
    use_R   = True if len(R_DATA) > 1 else False
    
    if use_org:
        X_trn = np.ascontiguousarray(X_DATA[trn_idx], dtype=np.float32)  # Materializes training features as contiguous float32 memory.
        X_val = np.ascontiguousarray(X_DATA[val_idx], dtype=np.float32)
        del X_DATA
        gc.collect()

        Y_trn = np.ascontiguousarray(Y_DATA[trn_idx], dtype=np.float32)
        Y_val = np.ascontiguousarray(Y_DATA[val_idx], dtype=np.float32)
        del Y_DATA
        gc.collect()
        
        W_trn = np.ascontiguousarray(W_DATA[trn_idx], dtype=np.float32)  # Aligns sample weights with the training subset.
        W_val = np.ascontiguousarray(W_DATA[val_idx], dtype=np.float32)
 #       del W_DATA
        gc.collect()

        if BASE == True and use_R:
            R_trn = np.ascontiguousarray(R_DATA[trn_idx], dtype=np.float32)
            R_val = np.ascontiguousarray(R_DATA[val_idx], dtype=np.float32)
#            del R_DATA
            gc.collect()

            trnSET = tf.data.Dataset.from_tensor_slices((X_trn, (Y_trn, R_trn, W_trn)))
            valSET = tf.data.Dataset.from_tensor_slices((X_val, (Y_val, R_val, W_val)))
        else:
            trnSET = tf.data.Dataset.from_tensor_slices((X_trn, Y_trn, W_trn))  # Builds the standard weighted classification dataset.
            valSET = tf.data.Dataset.from_tensor_slices((X_val, Y_val, W_val))

#       trnSET = tf.data.Dataset.from_generator(lambda: ( (X_DATA[i], Y_DATA[i]) for i in trn_idx ),
#           output_signature=(tf.TensorSpec(shape=X_DATA.shape[1:], dtype = tf.as_dtype(X_DATA.dtype)),
#                             tf.TensorSpec(shape=Y_DATA.shape[1:], dtype = tf.as_dtype(Y_DATA.dtype))))
#       valSET = tf.data.Dataset.from_generator(lambda: ( (X_DATA[i], Y_DATA[i]) for i in val_idx ),
#           output_signature=(tf.TensorSpec(shape=X_DATA.shape[1:], dtype = tf.as_dtype(X_DATA.dtype)),
#                             tf.TensorSpec(shape=Y_DATA.shape[1:], dtype = tf.as_dtype(Y_DATA.dtype))))
        if SHUFFLE == True:
            trnSET = (trnSET.take(nTRN) .cache()
                     .shuffle(min(nTRN,65536), reshuffle_each_iteration = True)
                     .batch(nBATCH, drop_remainder=True)
                     .prefetch(tf.data.AUTOTUNE)
#                    .repeat()
                     )
        else:
            trnSET = (trnSET.take(nTRN) .cache()
                     .batch(nBATCH, drop_remainder=True)
                     .prefetch(tf.data.AUTOTUNE)
#                    .repeat()
                     )
        valSET = (valSET.take(nVAL) .cache()
            .batch(nBATCH, drop_remainder=False)
            .prefetch(tf.data.AUTOTUNE))
    else:
        ##############
        import math
        import numpy as np
        from tensorflow.keras.utils import Sequence

        class IndexedSequence(Sequence):
            def __init__(self, X, y, indices, W=None, batch_size=8, shuffle=False, **kwargs):
                super().__init__(**kwargs)
                self.X = X
                self.y = y
                self.W = W
                self.indices    = np.asarray(indices, dtype=np.int64)
                self.batch_size = int(batch_size)
                self.shuffle    = bool(shuffle)
                self.order      = np.arange(len(self.indices), dtype=np.int64)
                self.on_epoch_end()

            def __len__(self):
                return math.ceil(len(self.indices) / self.batch_size)

            def __getitem__(self, idx):
                s = idx * self.batch_size
                e = min(s + self.batch_size, len(self.order))
                batch_ids = self.indices[self.order[s:e]]
                Xb = np.ascontiguousarray(self.X[batch_ids], dtype=np.float32)
                yb = np.ascontiguousarray(self.y[batch_ids], dtype=np.float32)
                if self.W is None:
                    return Xb, yb
                Wb = np.ascontiguousarray(self.W[batch_ids], dtype=np.float32).reshape(-1)
                return Xb, yb, Wb

            def on_epoch_end(self):
                if self.shuffle: np.random.shuffle(self.order)
        ##############
        trnSET = IndexedSequence(X_DATA, Y_DATA, trn_idx, W=W_DATA, batch_size=nBATCH, shuffle=SHUFFLE)
        valSET = IndexedSequence(X_DATA, Y_DATA, val_idx, W=W_DATA, batch_size=nBATCH, shuffle=False)


    history = model.fit(trnSET,validation_data=valSET,validation_freq=1,  # Starts training with validation evaluated every epoch.
            steps_per_epoch  = trn_step,
            validation_steps = val_step,
#           batch_size       = nBATCH,
            epochs           = epochs,
            shuffle          = SHUFFLE,
            callbacks        = callbacks)
    
    new_name     = base_path / f'{MODE}{conf_name}.keras'
    old_name     = base_path / f'{MODE}{conf_name}_LOSS.keras'
    last_name    = base_path / f'{MODE}{conf_name}_LAST.keras'
    weight_name1 = base_path / f'{MODE}{conf_name}_LOSS.weights.h5'
    weight_name2 = base_path / f'{MODE}{conf_name}_ACC.weights.h5'
    
    if BASE == True: model.base.save(last_name)
    else: model.save(last_name)

    acc_limit = 0.60

    if not os.path.exists(weight_name1): raise FileNotFoundError(f'Weight file not found: {weight_name1}')
    if not os.path.exists(weight_name2): raise FileNotFoundError(f'Weight file not found: {weight_name2}')

    model.load_weights(weight_name1)

    R         = model.evaluate(valSET, steps=val_step, verbose=0, return_dict=True,)  # Evaluates the loss-selected checkpoint on validation data.
    val_acc   = R.get('acc', None)
    val_w_acc = R.get('w_acc', None)

    if val_acc is None:
        raise ValueError(f'acc not found in evaluate result keys: {list(R.keys())}')

    msg = (f'\t LOSS weights validation acc={val_acc:.4f}, w_acc={val_w_acc}')
    console.print(Text(msg, style=style2))

    if val_acc >= acc_limit:  # Keeps the loss-selected checkpoint only when validation accuracy clears the threshold.
        weight_name = weight_name1
        msg = f'\t Using LOSS: val_acc={val_acc:.4f} >= {acc_limit:.2f}'
        console.print(Text(msg, style=style2))
        model.load_weights(weight_name1)
    else:
        weight_name = weight_name2
        msg = f'\t Using ACC: val_acc={val_acc:.4f} < {acc_limit:.2f}'
        console.print(Text(msg, style=style2))
        model.load_weights(weight_name2)  # Falls back to the accuracy-selected checkpoint when required.

    if BASE == True: model.base.save(old_name)
    else: model.save(old_name)

    if os.path.exists(old_name):
#       model.save(new_name)
        os.rename(old_name, new_name)  # Promotes the selected checkpoint to the canonical final model filename.
        msg = f'\t Renamed {old_name} -> {new_name}'
        console.print(Text(msg,style=style2))
    else:
        msg = f'\t File {old_name} does not exist!'
        console.print(Text(msg,style=style2))
#    E_MODEL_AUX.INFO_MODEL(history, epochs)
    
    try: model.stop_training = True
    except Exception: pass

    try: model.optimizer.finalize_variable_values(model.trainable_variables)
    except Exception: pass

    try: del model.optimizer
    except Exception: pass

    for cb in callbacks:
        try: cb.set_model(None)
        except Exception: pass
        
    del history
    del callbacks
    del trnSET, valSET
    del model
    if use_org:
        del X_trn, X_val
        del Y_trn, Y_val
        del W_trn, W_val

    del R
    tf.keras.backend.clear_session(free_memory=True)  # Releases TensorFlow graph and model resources after training.
    gc.collect()
    
##################################################################################
