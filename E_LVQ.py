style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def TLVQ_PREDICT(Fname, model, X_np, device=None, tau=1.0, mode='min'):
    """
    mode:
      - 'min':  score_c = -min_j d(x, w_j) over prototypes of class c
      - 'lse':  score_c = logsumexp(-d(x, w_j)/tau) over prototypes of class c  (smoother)
    tau: temperature for softening (only used in 'lse' and in softmax)
    """
    import numpy as np
    import os
    import sys
    import torch
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom TLVQ_PREDICT function in E_LVQ.py:'
    console.print(Text(msg0,style=style3))
    
    if device is None: device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    W    = torch.as_tensor(model['W'],    dtype=torch.float32, device=device)
    Wlab = torch.as_tensor(model['Wlab'], dtype=torch.long,    device=device)
    X    = torch.as_tensor(X_np,          dtype=torch.float32, device=device)

    
    if Fname == None: variant = model.get('variant', 'glvq').lower()
    else:
        stem    = os.path.splitext(os.path.basename(Fname))[0]   # "_TIP7_layer_glvq"
        variant = stem.rsplit("_", 1)[-1].lower()
    print('variant: ', variant)
    # --- Compute the (B,M) prototype-distance matrix consistently with the training implementation. ---
    with torch.no_grad():
        if variant in ('lvq1','lvq21','lvq3','glvq','rslvq'):
            X2 = (X * X).sum(dim=1, keepdim=True)
            W2 = (W * W).sum(dim=1, keepdim=True).t()
            d2 = X2 + W2 - 2.0 * (X @ W.t())  # Computes squared Euclidean distances to every prototype without torch.cdist.

        elif variant == 'grlvq':
            a = torch.as_tensor(model['a_logits'], dtype=torch.float32, device=device)
            lam = torch.softmax(a, dim=0)  # Converts learned relevance logits into normalized feature weights.
            X2 = (X * X) @ lam
            W2 = (W * W) @ lam
            XW = (X * lam) @ W.t()
            d2 = X2[:, None] + W2[None, :] - 2.0 * XW

        elif variant == 'gmlvq':
            L  = torch.as_tensor(model['L'], dtype=torch.float32, device=device)
            ZX = X @ L  # Projects samples into the learned global metric space.
            ZW = W @ L
            Z2x = (ZX * ZX).sum(dim=1, keepdim=True)
            Z2w = (ZW * ZW).sum(dim=1, keepdim=True).t()
            d2  = Z2x + Z2w - 2.0 * (ZX @ ZW.t())

        elif variant == 'lgmlvq':
            d2 = torch.empty((X.shape[0], W.shape[0]), device=device, dtype=torch.float32)
            for c, Lc_np in model['L_by_class'].items():
                Lc = torch.as_tensor(Lc_np, dtype=torch.float32, device=device)
                mask = (Wlab == int(c))
                if mask.any():
                    Wc = W[mask]
                    ZX = X @ Lc
                    ZW = Wc @ Lc
                    Z2x = (ZX * ZX).sum(dim=1, keepdim=True)
                    Z2w = (ZW * ZW).sum(dim=1, keepdim=True).t()
                    d2c = Z2x + Z2w - 2.0 * (ZX @ ZW.t())
                    d2[:, mask] = d2c
        else: sys.exit('ValueError: ' + f'Unknown variant={variant}')

        # --- Convert prototype distances into one score per class. ---
        classes = torch.tensor([0, 1], device=device)
        scores  = []
        for c in classes:
            mask = (Wlab == c)
            if   mode == 'min': sc = -d2[:, mask].min(dim=1).values
            elif mode == 'lse': sc = torch.logsumexp(-d2[:, mask] / max(tau, 1e-12), dim=1)
            else: sys.exit('ValueError: mode must be min or lse')
            scores.append(sc)

        S = torch.stack(scores, dim=1)  # (B,2)
        proba = torch.softmax(S / max(tau, 1e-12), dim=1)  # Converts class scores into normalized probabilities using temperature scaling.
        return proba.detach().cpu().numpy()
##################################################################################
def GLVQ(X_FLT, Y_FLT, trn_idx, val_idx,
                   proto_per_class=16, max_runs=50, batch_size=4096,
                   step_size=0.1, random_state=42):
    import E_PERF
    import numpy as np
    from sklvq.models import GLVQ  # try GMLVQ, LGMLVQ later
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom GLVQ function in E_LVQ.py:'
    console.print(Text(msg0,style=style3))
    
    X_trn = np.asarray(X_FLT[trn_idx], dtype=np.float32)
    y_trn = np.asarray(Y_FLT[trn_idx], dtype=np.int64)
    X_val = np.asarray(X_FLT[val_idx], dtype=np.float32)
    y_val = np.asarray(Y_FLT[val_idx], dtype=np.int64)

    model = GLVQ(
        prototype_n_per_class=proto_per_class,
        solver_type='sgd',
        solver_params={ 'max_runs'  : max_runs,
                        'batch_size': batch_size,
                        'step_size' : step_size,},
        random_state=random_state,
    )

    model.fit(X_trn, y_trn)  # Fits the prototype model only on the training subset.
    yhat_trn = model.predict(X_trn)
    yhat_val = model.predict(X_val)
    E_PERF.print_metric('LVQ TRAIN', y_trn, yhat_trn,verbose=1)
    E_PERF.print_metric('LVQ VAL'  , y_val, yhat_val,verbose=1)
    return model, yhat_val
##################################################################################
def VLVQ(X_FLT, Y_FLT, trn_idx, val_idx, variant='ALL', prototypes_per_class=4, max_iter=50, random_state=42, disp=True):
    import sys
    import E_PERF
    import numpy as np
    import math
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom VLVQ function in E_LVQ.py:'
    console.print(Text(msg0,style=style3))
    
    if not hasattr(np, 'math'): np.math = math
    if not hasattr(np, 'int'): np.int = int

    # --- Patch SciPy minimize(x0) to enforce 1D parameters and enable progress printing. ---
    def patch_minimize():
        from scipy.optimize import minimize as _scipy_minimize
        def _minimize_1d(fun, x0, *args, **kwargs):
            x0 = np.asarray(x0).ravel()
            cnt = {'k': 0}
            def fun_wrap(v):
                cnt['k'] += 1
                f = fun(v)
                if cnt['k'] % 20 == 0: print('fun_calls:', cnt['k'], 'f:', float(f), flush=True)
                return f

            opts = dict(kwargs.get('options', {}))
            opts.setdefault('disp', True)
            opts.setdefault('maxiter', 10)   # optimizer iterations
            opts.setdefault('maxfun', 80)    # objective evaluations (hard cap)
            kwargs['options'] = opts
            return _scipy_minimize(fun_wrap, x0, *args, **kwargs)
    
        for modname in ('sklearn_lvq.glvq', 'sklearn_lvq.grlvq', 'sklearn_lvq.gmlvq', 'sklearn_lvq.lgmlvq',
            'sklearn_lvq.rslvq', 'sklearn_lvq.mrslvq', 'sklearn_lvq.lmrslvq',):
            try:
                mod = __import__(modname, fromlist=['minimize'])
                if hasattr(mod, 'minimize'): mod.minimize = _minimize_1d
            except Exception: pass

    patch_minimize()
    
    from sklearn_lvq import (
        GlvqModel, GrlvqModel, GmlvqModel, LgmlvqModel,
        RslvqModel, MrslvqModel, LmrslvqModel)

    '''
    n_sub=10000
    def strat_subsample(idx, y, n_total=20000, seed=42):
        rng = np.random.default_rng(seed)
        idx = np.asarray(idx)
        yidx = y[idx]
        idx0 = idx[yidx == 0]
        idx1 = idx[yidx == 1]
        n0 = n_total // 2
        n1 = n_total - n0
        s0 = rng.choice(idx0, size=min(n0, idx0.size), replace=False)
        s1 = rng.choice(idx1, size=min(n1, idx1.size), replace=False)
        sub = np.concatenate([s0, s1])
        rng.shuffle(sub)
        return sub

    if n_sub is not None and n_sub > 0 and n_sub < len(trn_idx):
        trn_idx = strat_subsample(trn_idx, Y_FLT, n_sub, random_state)
    '''
    X_trn = np.ascontiguousarray(X_FLT[trn_idx], dtype=np.float64)
    X_val = np.ascontiguousarray(X_FLT[val_idx], dtype=np.float64)
    X_tst = np.ascontiguousarray(X_FLT[-10000:], dtype=np.float64)
    y_trn = np.asarray(Y_FLT[trn_idx], dtype=np.int64)
    y_val = np.asarray(Y_FLT[val_idx], dtype=np.int64)
    y_tst = np.asarray(Y_FLT[-10000:], dtype=np.int64)
    
    VARIANTS = {'glvq'   : GlvqModel,
                'grlvq'  : GrlvqModel,
                'gmlvq'  : GmlvqModel,
                'lgmlvq' : LgmlvqModel,
                'rslvq'  : RslvqModel,
                'lmrslvq': LmrslvqModel,
                'mrslvq' : MrslvqModel,}
    
    if variant != 'ALL':
        key = variant.lower()
        if key not in VARIANTS: sys.exit('ValueError: ' + f'Unknown variant={variant}. Use one of: {list(VARIANTS.keys())}')

        ModelCls = VARIANTS[key]
        model = ModelCls(prototypes_per_class=prototypes_per_class, max_iter=max_iter, random_state=random_state)
        model.fit(X_trn, y_trn)
        yhat_trn = model.predict(X_trn)
        yhat_val = model.predict(X_val)
        yhat_tst = model.predict(X_tst)
    else:
        for key in VARIANTS:
            print(key)
            ModelCls = VARIANTS[key]
            model = ModelCls(prototypes_per_class=prototypes_per_class, max_iter=max_iter, random_state=random_state)

            model.fit(X_trn, y_trn)
            yhat_trn = model.predict(X_trn)
            yhat_val = model.predict(X_val)
            yhat_tst = model.predict(X_tst)
            print(key)
            E_PERF.print_metric('LVQ TRAIN', y_trn, yhat_trn,verbose=1)
            E_PERF.print_metric('LVQ VAL'  , y_val, yhat_val,verbose=1)
            E_PERF.print_metric('LVQ TEST' , y_tst, yhat_tst,verbose=1)
    return model, yhat_val
##################################################################################
import torch
import numpy as np
##################################################################################
def _d2_euclid(Xb, W):  # Computes squared Euclidean distances between a batch and all prototypes.
    """(B,M) squared Euclidean distances.
    Uses the expansion ||x-w||^2 = ||x||^2 + ||w||^2 - 2 x·w.
    This avoids torch.cdist() which can be non-differentiable on some MPS builds.
    """
    X2 = (Xb * Xb).sum(dim=1, keepdim=True)          # (B,1)
    W2 = (W * W).sum(dim=1, keepdim=True).t()        # (1,M)
    return X2 + W2 - 2.0 * (Xb @ W.t())              # (B,M)
##################################################################################
def _d2_cosine(Xb, W, eps=1e-12):  # Computes cosine distance between samples and prototypes.
    Xn = Xb / (Xb.norm(dim=1, keepdim=True) + eps)
    Wn = W  / (W.norm(dim=1, keepdim=True) + eps)
    # cosine distance (monotonic); squared not needed
    return 1.0 - (Xn @ Wn.t())
##################################################################################
def _d2_grlvq(Xb, W, a_logits):  # Computes GRLVQ distances using learned diagonal relevance weights.
    # diagonal relevance weights: lam = softmax(a), sum(lam)=1
    lam = torch.softmax(a_logits, dim=0)  # (d,)
    X2 = (Xb * Xb) @ lam                  # (B,)
    W2 = (W * W) @ lam                    # (M,)
    XW = (Xb * lam) @ W.t()               # (B,M)
    return X2[:, None] + W2[None, :] - 2.0 * XW
##################################################################################
def _d2_gmlvq(Xb, W, L):  # Computes distances after a learned global linear projection.
    # learn linear transform: z = x @ L ; metric = ||z_x - z_w||^2
    # Xb: (B,d) W:(M,d) L:(d,p)
    ZX = Xb @ L            # (B,p)
    ZW = W  @ L            # (M,p)
    Z2x = (ZX * ZX).sum(dim=1, keepdim=True)         # (B,1)
    Z2w = (ZW * ZW).sum(dim=1, keepdim=True).t()     # (1,M)
    return Z2x + Z2w - 2.0 * (ZX @ ZW.t())
##################################################################################
def _d2_lgmlvq(Xb, W, Wlab, L_by_class, yb=None):  # Computes class-local metric distances using one projection matrix per prototype class.
    # local transform per class label of each prototype: L[c] used for prototypes with label c
    # computes (B,M) distances by grouping prototypes by class label.
    # L_by_class: dict[int]->(d,p)
    B = Xb.shape[0]
    M = W.shape[0]
    out = torch.empty((B, M), device=Xb.device, dtype=Xb.dtype)
    for c, Lc in L_by_class.items():
        mask = (Wlab == c)
        if mask.any():
            Wc = W[mask]
            d2c = _d2_gmlvq(Xb, Wc, Lc)           # (B, Mc)
            out[:, mask] = d2c
    return out
##################################################################################
@torch.no_grad()
def _init_prototypes_from_data(X, y, proto_per_class=8, seed=42, device='cpu'):
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    classes = torch.unique(y).tolist()
    protos = []
    plabs = []
    for c in classes:
        idx = torch.where(y == c)[0]
        if idx.numel() == 0:
            continue
        k = min(proto_per_class, idx.numel())
        pick = idx[torch.randperm(idx.numel(), generator=g, device=device)[:k]]
        protos.append(X[pick].clone())
        plabs.append(torch.full((k,), int(c), dtype=torch.long, device=device))
    W = torch.cat(protos, dim=0)        # (M, d)
    Wlab = torch.cat(plabs, dim=0)      # (M,)
    return W, Wlab
##################################################################################
def LVQ_MODEL(Fname, X_np, y_np, trn_idx, val_idx, *,  # Trains the custom PyTorch LVQ family selected from the model filename suffix.
    proto_per_class = 32,
    epochs          = 256,
    batch_size      = 1024*16,
    lr              = 0.01,
# Larger window: more samples qualify ⇒ more aggressive boundary shaping; can improve accuracy, but too large can cause instability/overfitting
# If training improves but val/test gets worse or oscillates → decrease window.
    window          = 0.25, # lvq21 lvq3
# eps_lvq3 = 0 LVQ3 collapses to “LVQ2.1 behavior” (you lose the LVQ3 extra step).
# Increasing eps_lvq3 tends to:
#   make prototypes better represent the “bulk” of each class,
#   make the decision boundary less “spiky”,
#   potentially reduce variance across runs.
# Decreasing it tends to:
#   keep LVQ3 closer to LVQ2.1’s aggressive boundary shapin
    eps_lvq3        = 0.05, # lvq3

# Small beta_glvq (soft / gentle)
#   sigmoid(beta*mu) is nearly linear around 0
#   gradients are mild, updates are conservative
#   often more stable, but may converge slower or underfit
# Large beta_glvq (hard / aggressive)
#   sigmoid becomes close to a step function
#   points with mu near 0 get very large gradients
#   can sharpen the boundary faster, but also:
#   saturates gradients for very good / very bad points (mu far from 0)
#   can cause instability (oscillation) if lr is not reduced
#   increases “confidence” (more extreme margins)
    beta_glvq       = 2.0,

# Smaller p_dim (e.g., 8, 16, 32):
#   stronger dimensionality reduction
#   less capacity, often more regularization
#   can generalize better, trains faster
# Larger p_dim (e.g., 64, 128, up to d):
#   more capacity (can fit complex class geometry)
#   higher risk of overfitting
#   slower (more compute, more parameters)
    p_dim           = 8,     # projection dim for (L) in gmlvq/lgmlvq
    
# Too large lr_metric
#   The metric changes faster than prototypes can adapt.
#   unstable training (val oscillations)
#   metric “blow-up” (distances become huge → saturated scores / overconfidence)
#   in GMLVQ/LGMLVQ: overfitting (train ↑, val/test ↓)
# Too small lr_metric
#   Metric barely moves → model behaves closer to GLVQ (or even LVQ with fixed metric).
#   slower improvement
#   less benefit from GRLVQ/GMLVQ/LGMLVQ capacity
# Balanced lr_metric
#   Metric adapts gradually while prototypes settle.
#   Typically best generalization.
    lr_metric       = None,   # grlvq gmlvq lgmlvq if None, use lr
# Small rslvq_tau (hard / WTA-like)
#   responsibilities collapse to the nearest prototype
#   training behaves closer to LVQ1-like hard competition
#   can converge fast, but can be unstable and can get stuck (prototype starvation)

# Large rslvq_tau (soft)
#   many prototypes get nonzero responsibility per sample
#   updates are smoother, more “EM-like”
#   often more stable, but can underfit (prototypes blur, boundary less sharp)
    rslvq_tau       = 1.0,    # temperature for soft assignment
    seed            = 42, device=None):
    import E_PERF
    import torch
    import os
    import sys
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom LVQ_MODEL function in E_LVQ.py:'
    console.print(Text(msg0,style=style3))
    
    if device is None: device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    stem        = os.path.splitext(os.path.basename(Fname))[0]
    variant     = stem.rsplit('_', 1)[-1].lower()
    variant     = variant.lower()
    supported   = ('lvq1','lvq21','lvq3','glvq','grlvq','gmlvq','lgmlvq','rslvq')
    if variant not in supported: sys.exit('ValueError: ' + f'variant must be one of: {supported}')

    if variant == 'grlvq' : lr_metric = 0.10*lr
    if variant == 'gmlvq' : lr_metric = 0.10*lr
    if variant == 'lgmlvq': lr_metric = 0.05*lr
    if lr_metric is None  : lr_metric = lr

    X = torch.as_tensor(X_np, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_np, dtype=torch.long   , device=device)

    trn_idx_t = torch.as_tensor(trn_idx, dtype=torch.long, device=device)
    Xtr = X.index_select(0, trn_idx_t)
    ytr = y.index_select(0, trn_idx_t)

    W, Wlab = _init_prototypes_from_data(Xtr, ytr, proto_per_class=proto_per_class, seed=seed, device=device)  # Initializes prototypes exclusively from the training subset.
    W = W.contiguous().detach()
    if variant in ('glvq','grlvq','gmlvq','lgmlvq','rslvq'): W.requires_grad_(True)
    Wlab = Wlab.contiguous()

    # Parameters used only by relevance- and metric-learning LVQ variants.
    d = Xtr.shape[1]
    classes = torch.unique(ytr).tolist()

    a_logits    = None
    L           = None
    L_by_class  = None

    if variant == 'grlvq':
        a_logits = torch.zeros(d, device=device, dtype=torch.float32, requires_grad=True)

    if variant == 'gmlvq':
        p = min(int(p_dim), d)
        L = (0.01 * torch.randn(d, p, device=device, dtype=torch.float32)).requires_grad_(True)

    if variant == 'lgmlvq':
        p = min(int(p_dim), d)
        L_by_class = {
            int(c): (0.01 * torch.randn(d, p, device=device, dtype=torch.float32)).requires_grad_(True)
            for c in classes
        }

    # Use Adam for gradient-based variants while retaining rule-based updates for LVQ1/LVQ2.1/LVQ3.
    opt = None
    if variant in ('glvq','grlvq','gmlvq','lgmlvq','rslvq'):
        params = [{'params': [W], 'lr': lr}]
        if a_logits is not None  : params.append({'params': [a_logits], 'lr': lr_metric})
        if L is not None         : params.append({'params': [L], 'lr': lr_metric})
        if L_by_class is not None: params.append({'params': list(L_by_class.values()), 'lr': lr_metric})
        opt = torch.optim.Adam(params)  # Creates a joint optimizer for prototypes and any learned metric parameters.

    if variant in ('glvq','grlvq','gmlvq','lgmlvq','rslvq'):
        if not W.requires_grad:
            sys.exit('RuntimeError: LVQ_MODEL: W does not require grad; gradient-based variants need W.requires_grad_(True)')

    def d2_any(Xb, yb=None):  # Routes distance computation to the metric associated with the active LVQ variant.
        if variant in ('lvq1','lvq21','lvq3','glvq','rslvq'): return _d2_euclid(Xb, W)
        if variant == 'grlvq': return _d2_grlvq(Xb, W, a_logits)
        if variant == 'gmlvq': return _d2_gmlvq(Xb, W, L)
        if variant == 'lgmlvq': return _d2_lgmlvq(Xb, W, Wlab, L_by_class, yb=yb)
        sys.exit('RuntimeError: unreachable')

    @torch.no_grad()
    def predict_t(Xb):  # Predicts the class of the nearest prototype under the active metric.
        d2 = d2_any(Xb)
        j = torch.argmin(d2, dim=1)
        return Wlab[j]

    def _mcc_np(y_true, y_pred):
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        denom = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        if denom == 0:
            return 0.0
        return float((tp*tn - fp*fn) / np.sqrt(denom))
    
    n = Xtr.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    idx0 = torch.where(ytr == 0)[0]
    idx1 = torch.where(ytr == 1)[0]
    
    # --- Early-stopping state based on validation MCC. ---
    early_stop  = True
    patience    = 25  # Stops training after this many validation evaluations without sufficient MCC improvement.
    min_delta   = 1e-4  # Minimum MCC increase required to count as a validation improvement.
    eval_every  = 1
    best_score  = -1e18
    best_ep     = -1
    bad_count   = 0
    best        = {}

    val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    Xva = X.index_select(0, val_idx_t)
    yva_np = y_np[val_idx].astype(np.int64)

    for ep in range(epochs):
        perm = torch.randperm(n, generator=g, device=device)  # Shuffles training-sample order at the start of each epoch.

        for i in range(0, n, batch_size):
#           ######################
            b = perm[i:i + batch_size]
            Xb = Xtr[b]
            yb = ytr[b]
            if variant in ('lvq1','lvq21','lvq3'):
                if idx0.numel() > 0 and idx1.numel() > 0:
                    k0 = batch_size // 2
                    k1 = batch_size - k0
                    b0 = idx0[torch.randint(0, idx0.numel(), (k0,), generator=g, device=device)]
                    b1 = idx1[torch.randint(0, idx1.numel(), (k1,), generator=g, device=device)]
                    b  = torch.cat([b0, b1])
                    b  = b[torch.randperm(b.numel(), generator=g, device=device)]
                    Xb = Xtr[b]
                    yb = ytr[b]
                with torch.no_grad():
                    d2 = _d2_euclid(Xb, W) # d2 = _d2_cosine(Xb, W)
                    j1 = torch.argmin(d2, dim=1)
                    d2_masked = d2.clone()
                    d2_masked[torch.arange(d2.shape[0], device=device), j1] = float('inf')
                    j2 = torch.argmin(d2_masked, dim=1)

                    w1 = W.index_select(0, j1)
                    w2 = W.index_select(0, j2)
                    c1 = Wlab.index_select(0, j1)
                    c2 = Wlab.index_select(0, j2)

                    x_minus_w1 = (Xb - w1)
                    x_minus_w2 = (Xb - w2)

                    if variant == 'lvq1':
                        correct = (c1 == yb)
                        signed  = torch.where(correct[:, None], +x_minus_w1, -x_minus_w1)  # (B,d)
                        upd     = torch.zeros_like(W)
                        upd.index_add_(0, j1, signed)
                        cnt = torch.zeros((W.shape[0],), device=device, dtype=W.dtype)
                        cnt.index_add_(0, j1, torch.ones((j1.shape[0],), device=device, dtype=W.dtype))
                        mask = cnt > 0
                        upd[mask] /= cnt[mask, None]     # mean update per prototype
                        W += lr * upd
                    else:
                        d1           = d2[torch.arange(d2.shape[0], device=device), j1]
                        d2r          = d2[torch.arange(d2.shape[0], device=device), j2]
                        in_window    = (torch.abs(d1 - d2r) < window)
                        diff_classes = (c1 != c2)
                        one_correct  = (c1 == yb) ^ (c2 == yb)
                        do_update    = in_window & diff_classes & one_correct
                        w1_correct   = (c1 == yb)

                        idx = torch.where(do_update)[0]
                        if idx.numel() > 0:
                            d1_sel = x_minus_w1.index_select(0, idx)
                            d2_sel = x_minus_w2.index_select(0, idx)
                            w1c_sel = w1_correct.index_select(0, idx)

                            delta1_sel = torch.where(w1c_sel[:, None], +lr * d1_sel, -lr * d1_sel)
                            delta2_sel = torch.where(w1c_sel[:, None], -lr * d2_sel, +lr * d2_sel)

                            W.index_add_(0, j1.index_select(0, idx), delta1_sel)
                            W.index_add_(0, j2.index_select(0, idx), delta2_sel)

                        if variant == 'lvq3':
                            both_correct = in_window & (c1 == yb) & (c2 == yb) & diff_classes
                            idx3 = torch.where(both_correct)[0]
                            if idx3.numel() > 0:
                                d1_3 = x_minus_w1.index_select(0, idx3)
                                d2_3 = x_minus_w2.index_select(0, idx3)
                                W.index_add_(0, j1.index_select(0, idx3), +eps_lvq3 * lr * d1_3)
                                W.index_add_(0, j2.index_select(0, idx3), +eps_lvq3 * lr * d2_3)
                continue
            if variant in ('glvq','grlvq','gmlvq','lgmlvq'):
                d2 = d2_any(Xb, yb=yb)
                same = (Wlab[None, :] == yb[:, None])
                inf = torch.tensor(float('inf'), device=device)

                d_pos = torch.where(same, d2, inf).min(dim=1).values
                d_neg = torch.where(~same, d2, inf).min(dim=1).values
                mu = (d_pos - d_neg) / (d_pos + d_neg + 1e-12)  # Forms the normalized GLVQ margin between nearest correct and incorrect prototypes.
                loss = torch.sigmoid(beta_glvq * mu).mean()  # Optimizes a smooth margin loss for GLVQ-family variants.

                if a_logits is not None:
                    lam = torch.softmax(a_logits, dim=0)
                    loss = loss + 1e-3 * (lam * torch.log(lam + 1e-12)).sum()   # minimize negative entropy
                    loss = loss + 1e-5 * (a_logits * a_logits).mean()

                opt.zero_grad(set_to_none=True)  # Clears stale gradients before each gradient-based update.
                if not loss.requires_grad:
                    sys.exit('RuntimeError: LVQ_MODEL: loss has no grad_fn. This usually means distances were computed with a non-differentiable op on this device. \n Try device=cpu or ensure _d2_* avoids torch.cdist().')
                loss.backward()  # Backpropagates the active LVQ objective through prototypes and metric parameters.
                torch.nn.utils.clip_grad_norm_([W], 5.0)
                if a_logits is not None  : torch.nn.utils.clip_grad_norm_([a_logits], 1.0)
                if L is not None         : torch.nn.utils.clip_grad_norm_([L], 1.0)
                if L_by_class is not None: torch.nn.utils.clip_grad_norm_(list(L_by_class.values()), 1.0)
                opt.step()  # Applies one optimizer update to the learnable LVQ parameters.

                with torch.no_grad():
                    if a_logits is not None: a_logits.clamp_(-10.0, 10.0)
                    if L is not None:
                        nrm = torch.linalg.norm(L)
                        if torch.isfinite(nrm) and nrm > 0: L.div_(nrm)
                    if L_by_class is not None:
                        for Lc in L_by_class.values():
                            nrm = torch.linalg.norm(Lc)
                            if torch.isfinite(nrm) and nrm > 0: Lc.div_(nrm)
                continue
            if variant == 'rslvq':
                d2 = _d2_euclid(Xb, W)  # use euclid here; you can combine with grlvq later
                tau0 = float(d2.min(dim=1).values.median().item())
#               tau_eff = tau0
#               tau_eff = max(tau0, 1e-6)
                tau_eff = max(tau0 * rslvq_tau, 1e-6)  # Scales RSLVQ assignment temperature from the current batch distance distribution.
                logp = torch.log_softmax(-d2 / (tau_eff + 1e-12), dim=1) # (B,M)
                same = (Wlab[None, :] == yb[:, None])
                logp_correct = torch.logsumexp(torch.where(same, logp, torch.tensor(-1e9, device=device)), dim=1)
                loss = (-logp_correct).mean()

                opt.zero_grad(set_to_none=True)  # Clears stale gradients before each gradient-based update.
                loss.backward()  # Backpropagates the active LVQ objective through prototypes and metric parameters.
                opt.step()  # Applies one optimizer update to the learnable LVQ parameters.
                continue
#           ######################
#           Early-stopping evaluation using validation MCC. ---
            if early_stop and ((ep + 1) % eval_every == 0):
                with torch.no_grad(): yhat_va_t = predict_t(Xva)
                yhat_va = yhat_va_t.detach().cpu().numpy().astype(np.int64)

                score = _mcc_np(yva_np, yhat_va)  # Uses validation MCC as the early-stopping objective.
                if score > best_score + min_delta:
                    best_score = score
                    best_ep    = ep
                    bad_count  = 0
                    best['W'] = W.detach().clone()
                    if a_logits is not None  : best['a_logits'] = a_logits.detach().clone()
                    if L is not None         : best['L'] = L.detach().clone()
                    if L_by_class is not None: best['L_by_class'] = {c: Lc.detach().clone() for c, Lc in L_by_class.items()}
                else:
                    bad_count += 1
                    if bad_count >= patience:
                        with torch.no_grad():
                            if 'W' in best: W.copy_(best['W'])
                            if a_logits is not None and 'a_logits' in best: a_logits.copy_(best['a_logits'])
                            if L is not None and 'L' in best: L.copy_(best['L'])
                            if L_by_class is not None and 'L_by_class' in best:
                                for c, Lc in L_by_class.items():
                                    if c in best['L_by_class']: Lc.copy_(best['L_by_class'][c])
                        break
                

    model = {
        'W': W.detach().cpu().numpy().astype(np.float32, copy=False),
        'Wlab': Wlab.detach().cpu().numpy().astype(np.int64, copy=False),
        'variant': variant,
        'device_used': device,
        'proto_per_class': int(proto_per_class),
    }
    if a_logits is not None  : model['a_logits'] = a_logits.detach().cpu().numpy().astype(np.float32, copy=False)
    if L is not None         : model['L'] = L.detach().cpu().numpy().astype(np.float32, copy=False)
    if L_by_class is not None: model['L_by_class'] = {int(c): Lc.detach().cpu().numpy().astype(np.float32, copy=False) for c, Lc in L_by_class.items()}

    torch.save(model, Fname)  # Serializes learned prototypes, labels, and metric parameters to disk.
    print('saved:', Fname)
    '''
    # --- Metrics: use WTA predictions (nearest prototype) to avoid probability-mapping artifacts ---
    with torch.no_grad(): yhat_all_t = predict_t(X)
    yhat_all = yhat_all_t.detach().cpu().numpy().astype(int)

    E_PERF.print_metric(variant + ' TRAIN', y_np[trn_idx], yhat_all[trn_idx], verbose=1)
    E_PERF.print_metric(variant + ' VAL'  , y_np[val_idx], yhat_all[val_idx], verbose=1)
    E_PERF.print_metric(variant + ' TEST' , y_np[-10000:], yhat_all[-10000:], verbose=1)

    # --- Probabilities: compute with an automatic temperature inferred from validation margins ---
    # This avoids introducing a tunable tau while preventing extreme saturation.
    try:
        with torch.no_grad():
            Xva_t = X.index_select(0, torch.as_tensor(val_idx, dtype=torch.long, device=device))
            yva_t = y.index_select(0, torch.as_tensor(val_idx, dtype=torch.long, device=device))
            d2va = d2_any(Xva_t, yb=yva_t)
            same = (Wlab[None, :] == yva_t[:, None])
            inf = torch.tensor(float('inf'), device=device)
            dpos = torch.where(same, d2va, inf).min(dim=1).values
            dneg = torch.where(~same, d2va, inf).min(dim=1).values
            margin = (dneg - dpos).detach().cpu().numpy()

        tau_auto = float(np.median(np.abs(margin)) + 1e-12)
        model['tau_auto'] = tau_auto
        raw = TLVQ_PREDICT(None, model, X_np, tau=tau_auto, mode='lse')
    except Exception:
        raw = None
    print(raw)
    '''
##################################################################################
