style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def make_ret_data(price, H, kind='log', *, fee=0.0, tp=None, sl=None, q=0.0005, eps=1e-12):  # Builds forward-looking return targets from a price series.
    """
    Creates a future-return target array from a 1D price series.
    This function is mainly useful for preparing supervised-learning target data
    from financial price data. For each time index t, it computes a return-like
    value looking H steps into the future.

    Parameters
    ----------
    price : array-like 1D price series. It is converted internally to float64.

    H : int Forecast horizon. For most return types, the function compares price[t]
        with future prices up to price[t + H].

    kind : str, default='log' Type of target return to compute.

        'log'   : Computes log return: log(price[t + H] / price[t])
        'simple': Computes simple percentage return: (price[t + H] - price[t]) / price[t]
        'diff'  : Computes one-step raw price difference: price[t + 1] - price[t]
        'mfe'   : Maximum favorable excursion.
            For each t, computes the maximum log return reached during the next H bars:
                max_{k=1..H} log(price[t+k] / price[t])
        'mae'   : Maximum adverse excursion.
            For each t, computes the minimum log return reached during the next H bars:
                min_{k=1..H} log(price[t+k] / price[t])
        'mfe_mae': Computes: mfe + mae
            This combines upside potential and downside pain into one value.
        'barrier':
            Simulates a take-profit / stop-loss hit-first label.
            It checks future prices from t+1 to t+H.
            If log-return reaches +tp first, ret[t] = +tp.
            If log-return reaches -sl first, ret[t] = -sl.
            If neither is reached, ret[t] = 0.

    fee : float, default=0.0
        Optional transaction cost or penalty subtracted from valid return values.
    tp  : float or None
        Take-profit threshold for kind='barrier'.
        Must be provided when kind='barrier'.
    sl  : float or None
        Stop-loss threshold for kind='barrier'.
        Must be provided when kind='barrier'.
    q   : float or None, default=0.0005
        Dead-zone threshold for noise suppression.
        If abs(return) < q, the return is set to zero.
        Use q=None to disable this filtering.
    eps : float, default=1e-12
        Small numerical constant added to prices to avoid division by zero
        and log(0).

    Returns
    -------
    ret : np.ndarray
        Float32 array with shape (N, 1), where N is len(price).
        The last H rows are usually zero because there is not enough future data
        to compute an H-step future return.

    Notes
    -----
    - Internal calculations are done in float64 for numerical stability.
    - The returned array is converted to float32, which is usually suitable for ML.
    - For kind='log', 'simple', 'mfe', 'mae', 'mfe_mae', only indices
      0 to N-H-1 are valid.
    - For kind='diff', only indices 0 to N-2 are filled.
    """
    
    """
    log     : log(P[t+H]/P[t])                 simple  : (P[t+H]-P[t]) / P[t]
    mfe     : max_{k=1..H} log(P[t+k]/P[t])    mae     : min_{k=1..H} log(P[t+k]/P[t])
    mfe_mae : mfe + mae   (reward vs pain)     barrier : TP/SL hit-first in log-return space (needs tp, sl)
    tp,sl  : take profit, stop loss
    q      : optional dead-zone threshold. If |RET| < q => RET=0 (noise suppression)
    """
    
    import sys
    import numpy as np

    price = np.asarray(price, dtype=np.float64).reshape(-1)  # Use float64 internally to improve numerical stability.
    N     = price.shape[0]
    
    if H < 1: sys.exit('ValueError: H must be >= 1')
    if N <= H: sys.exit('ValueError: price length must be > H')

    ret       = np.zeros(N, dtype=np.float64)
    valid_end = N - H  # Samples beyond this point do not have a complete H-step future window.

    if   kind == 'log'   : ret[:valid_end] = np.log((price[H:] + eps) / (price[:-H] + eps))
    elif kind == 'simple': ret[:valid_end] = (price[H:] - price[:-H]) / (price[:-H] + eps)
    elif kind == 'diff'  : ret[:-1] = price[1:] - price[:-1]
    elif kind in ('mfe', 'mae', 'mfe_mae'):
        base     = price[:valid_end] + eps
        log_base = np.log(base)
        mfe      = np.full(valid_end, -np.inf, dtype=np.float64)
        mae      = np.full(valid_end, +np.inf, dtype=np.float64)
        # Scan all future offsets k = 1 ... H.
        for k in range(1, H + 1):
            r   = np.log(price[k:k + valid_end] + eps) - log_base
            mfe = np.maximum(mfe, r)
            mae = np.minimum(mae, r)
        # Store the selected excursion target.
        if   kind == 'mfe': ret[:valid_end] = mfe
        elif kind == 'mae': ret[:valid_end] = mae
        else: ret[:valid_end] = mfe + mae
    elif kind == 'barrier': # Take-profit / stop-loss hit-first target; the first breached barrier determines the label.
        if tp is None or sl is None: sys.exit('ValueError: For kind = barrier, you must provide tp and sl.')
        tp = float(tp)
        sl = float(sl)
        for t in range(valid_end):
            p0  = price[t] + eps
            hit = 0.0
            for k in range(1, H + 1):
                r = np.log((price[t + k] + eps) / p0)
                if r >= tp: hit = tp; break
                if r <= -sl: hit = -sl; break
            ret[t] = hit
    else: sys.exit('ValueError: Unsupported kind. Use: log, simple, diff, mfe, mae, mfe_mae, barrier')

    if fee and fee != 0.0: ret[:valid_end] -= float(fee)  # Apply the transaction-cost penalty only to valid targets.

    # Suppress very small returns by setting them to zero.
    if q is not None:  # Remove economically negligible movements through a configurable dead zone.
        q = float(q)
        m = np.abs(ret[:valid_end]) < q
        ret[:valid_end][m] = 0.0

    return ret.astype(np.float32).reshape(-1, 1)  # Return a column vector compatible with the training pipeline.
##################################################################################
def LOAD_R_DATA(fname, ASSET, H=1):  # Loads cached return targets or generates them from the asset price series.
    from pathlib import Path
    import pandas as pd
    import numpy as np

    cols = ['Close', 'log', 'simple', 'diff', 'mfe', 'mae', 'mfe_mae', 'barrier']

    if Path(fname).exists():  # Reuse the cached return-target file when available.
        R_DATA = pd.read_csv(fname, sep='\t')
        print(f'{fname} is loaded')
    else:
        fee = 0.0
        tp  = np.log(1.02)
        sl  = np.log(1.02)
        q   = 1e-4

        R1 = make_ret_data(ASSET['Close'], H=4,  kind='log',     fee=fee, tp=tp, sl=sl, q=q)
        R2 = make_ret_data(ASSET['Close'], H=4,  kind='simple',  fee=fee, tp=tp, sl=sl, q=q)
        R3 = make_ret_data(ASSET['Close'], H=1,  kind='diff',    fee=fee, tp=tp, sl=sl, q=q)
        R4 = make_ret_data(ASSET['Close'], H=16, kind='mfe',     fee=fee, tp=tp, sl=sl, q=q)
        R5 = make_ret_data(ASSET['Close'], H=16, kind='mae',     fee=fee, tp=tp, sl=sl, q=q)
        R6 = make_ret_data(ASSET['Close'], H=16, kind='mfe_mae', fee=fee, tp=tp, sl=sl, q=q)
        R7 = make_ret_data(ASSET['Close'], H=16, kind='barrier', fee=fee, tp=tp, sl=sl, q=q)

        R_DATA = pd.DataFrame(
            {
                'Close'  : np.asarray(ASSET['Close'], dtype=np.float32).ravel(),
                'log'    : np.asarray(R1, dtype=np.float32).ravel(),
                'simple' : np.asarray(R2, dtype=np.float32).ravel(),
                'diff'   : np.asarray(R3, dtype=np.float32).ravel(),
                'mfe'    : np.asarray(R4, dtype=np.float32).ravel(),
                'mae'    : np.asarray(R5, dtype=np.float32).ravel(),
                'mfe_mae': np.asarray(R6, dtype=np.float32).ravel(),
                'barrier': np.asarray(R7, dtype=np.float32).ravel(),
            },
            columns=cols
        )

        R_DATA.to_csv(fname, sep='\t', index=False, float_format='%.8g')  # Persist generated return targets for later runs.
        print(f'{fname} is created and loaded')

    return R_DATA
##################################################################################
def LOAD_W_DATA(fname, nDATA):  # Converts SIM.csv similarity and transition statistics into sample weights.
    from pathlib import Path
    import pandas as pd
    import numpy as np

    if not Path(fname).exists():
        print(f'{fname} is not found')
        return []

    sim = pd.read_csv(fname).rename(columns={'dmean(diff-same)': 'dmean', 'dmed(diff-same)': 'dmed'})  # Standardize similarity-column names used below.
    sim = sim.set_index('m')
    sim = sim.reindex(np.arange(nDATA))  # Align similarity rows exactly with the dataset sample indices.

    auc    = sim['auc'].to_numpy(np.float32)
    dmean  = sim['dmean'].to_numpy(np.float32)
    cohend = sim['cohend'].to_numpy(np.float32)
    txn    = sim['TXN'].fillna(0).to_numpy(np.float32)

    # similarity confidence
    w_auc = np.clip((auc - 0.50) / 0.50, 0.0, 1.0)  # Map AUC-based separability above random chance to [0, 1].
    w_d   = np.clip(dmean / 0.50, 0.0, 1.0)  # Reward larger same-class versus different-class distance separation.
    w_c   = np.clip(cohend / 1.50, 0.0, 1.0)  # Convert effect-size strength into a bounded confidence component.

    W_sim = 0.50 * w_auc + 0.25 * w_d + 0.25 * w_c  # Combine complementary similarity-confidence measures.
    W_sim = 0.5 + np.clip(W_sim, 0.0, 1.0)

    # TXN criticality boost
    W_txn = np.ones(nDATA, dtype=np.float32)  # Start from neutral weight before boosting transition-critical samples.
    W_txn[txn == 1] = 1
    W_txn[txn == 2] = 1.5
    W_txn[txn == 3] = 2
    W_txn[txn == 4] = 2.5
    W_txn[txn == 5] = 3

    W_DATA = W_sim * W_txn  # Combine geometric similarity confidence with transition criticality.
#    W_DATA =  W_txn

    W_DATA = np.nan_to_num(W_DATA, nan=1.0, posinf=1.0, neginf=0.05)  # Replace invalid weights with bounded fallback values.
    W_DATA = np.clip(W_DATA, 0.05,10.00).astype(np.float32)

    print(f'{fname} is loaded')
    return W_DATA
##################################################################################
#Case                           Weight effect
#near-zero future movement      low weight
#large future return            high weight
#large MFE/MAE movement         high weight
#barrier hit                    higher weight

def MAKE_R_WEIGHT(R_DATA, nDATA, w_min=0.50, w_max=2.00):  # Builds magnitude-based weights from future return characteristics.
    import numpy as np
    import pandas as pd

    if isinstance(R_DATA, pd.DataFrame): R = R_DATA.copy()
    else: raise ValueError("R_DATA must be a pandas DataFrame")

    logret  = R['log'].to_numpy(np.float32)
    mfe     = R['mfe'].to_numpy(np.float32)
    mae     = R['mae'].to_numpy(np.float32)
    barrier = R['barrier'].to_numpy(np.float32)

    # Economic magnitude score
    s_log     = np.abs(logret)
    s_mfe     = np.abs(mfe)
    s_mae     = np.abs(mae)
    s_barrier = np.abs(barrier)

    # Robust scale normalization
    def norm01(x):
        scale = np.nanpercentile(x, 95)  # Use a robust upper percentile so extreme outliers do not dominate scaling.
        if scale <= 0 or not np.isfinite(scale):
            return np.zeros_like(x, dtype=np.float32)
        return np.clip(x / scale, 0.0, 1.0).astype(np.float32)

    w_log     = norm01(s_log)
    w_mfe     = norm01(s_mfe)
    w_mae     = norm01(s_mae)
    w_barrier = norm01(s_barrier)

    W_R = (0.35 * w_log +
           0.25 * w_mfe +
           0.25 * w_mae +
           0.15 * w_barrier)  # Aggregate return magnitude, excursion, and barrier-hit importance.

    # Convert 0..1 score to usable sample-weight range
    W_R = w_min + (w_max - w_min) * W_R

    W_R = np.nan_to_num(W_R, nan=1.0, posinf=w_max, neginf=w_min)
    W_R = np.clip(W_R, w_min, w_max).astype(np.float32)

    return W_R.reshape(-1)
##################################################################################
def MAKE_R_WEIGHT_DIRECTIONAL(R_DATA, Y_DATA, w_min=0.50, w_max=2.50):  # Builds return weights that are consistent with the target trading direction.
    import numpy as np
    import pandas as pd

    R = R_DATA

    logret  = R['log'].to_numpy(np.float32)
    mfe     = R['mfe'].to_numpy(np.float32)
    mae     = R['mae'].to_numpy(np.float32)
    barrier = R['barrier'].to_numpy(np.float32)

    y = np.asarray(Y_DATA).reshape(-1).astype(np.float32)

    # Profit-consistent return magnitude
    # long label benefits from positive return
    # short label benefits from negative return
    signed_profit = y * logret  # Positive values indicate future returns aligned with the assigned class direction.

    s_profit  = np.maximum(signed_profit, 0.0)
    s_mfe     = np.abs(mfe)
    s_mae     = np.abs(mae)
    s_barrier = np.abs(barrier)

    def norm01(x):
        scale = np.nanpercentile(x, 95)  # Use a robust upper percentile so extreme outliers do not dominate scaling.
        if scale <= 0 or not np.isfinite(scale):
            return np.zeros_like(x, dtype=np.float32)
        return np.clip(x / scale, 0.0, 1.0).astype(np.float32)

    w_profit  = norm01(s_profit)
    w_mfe     = norm01(s_mfe)
    w_mae     = norm01(s_mae)
    w_barrier = norm01(s_barrier)

    W_R = (0.45 * w_profit +
           0.20 * w_mfe +
           0.20 * w_mae +
           0.15 * w_barrier)  # Aggregate direction-consistent profit, excursion, and barrier importance.

    W_R = w_min + (w_max - w_min) * W_R
    W_R = np.nan_to_num(W_R, nan=1.0, posinf=w_max, neginf=w_min)
    W_R = np.clip(W_R, w_min, w_max).astype(np.float32)

    return W_R.reshape(-1)
##################################################################################
##################################################################################
def GET_WR_DATA(Y_DATA, ASSET, R_NAME, SIM_NAME, w_min=0.25, w_max=5.00):  # Produces the final sample-weight vector and directional return weights.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text

    console = Console()
    msg0    = '\nfrom GET_WR_DATA function in CLASSIFIER_AUX.py:'
    console.print(Text(msg0, style=style3))

    y      = np.array(Y_DATA, copy=True).reshape(-1)  # Work on a flat copy so the original label array remains unchanged.
    n_data = int(ASSET.shape[0])

    if len(y) != n_data:
        msg1 = f'ValueError: Length mismatch: Y_DATA={len(y)} ASSET={n_data}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    valid_labels = np.isin(y, (-1, 1))  # This weighting scheme requires explicit short (-1) and long (+1) labels.
    if not np.all(valid_labels):
        invalid = np.unique(y[~valid_labels])
        raise ValueError(f'Y_DATA must contain only -1 and +1. Invalid labels: {invalid}')

    n_neg = int(np.count_nonzero(y == -1))
    n_pos = int(np.count_nonzero(y ==  1))

    if n_neg == 0 or n_pos == 0:
        msg1 = f'ValueError: Both classes must exist: n_neg={n_neg}, n_pos={n_pos}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    p_neg  = n_neg / len(y)
    p_pos  = n_pos / len(y)
    w_neg  = 0.5 / p_neg
    w_pos  = 0.5 / p_pos
    W_BAL  = np.where(y == 1, w_pos, w_neg).astype(np.float32)  # Inverse-frequency class balancing gives each class equal total influence.

    R_DATA = LOAD_R_DATA(R_NAME, ASSET, H=10)  # Load or generate forward-return descriptors used by the weighting logic.
    W_SIM  = LOAD_W_DATA(SIM_NAME, nDATA=n_data)  # similarity + TXN criticality; geometric confidence from SIM.csv.
    W_RET  = MAKE_R_WEIGHT_DIRECTIONAL(R_DATA, y) # economic return importance; emphasizes direction-consistent opportunities.

    W_SIM = np.asarray(W_SIM, dtype=np.float32).reshape(-1)
    W_RET = np.asarray(W_RET, dtype=np.float32).reshape(-1)

    if len(W_SIM) != n_data or len(W_RET) != n_data:
        msg1 = f'ValueError: Length mismatch: Y_DATA={len(y)}  W_SIM={len(W_SIM)} W_RET={len(W_RET)}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    W_DATA = W_SIM * W_RET * W_BAL  # Final importance combines similarity, economic relevance, and class balance.
    W_DATA = np.nan_to_num(W_DATA, nan=1.0, posinf=w_max, neginf=w_min)
    W_DATA = np.maximum(W_DATA, 1e-8)

    # Preserve relative importance without changing the global loss scale.
    mean_weight = float(np.mean(W_DATA))  # Preserve a stable global loss scale by normalizing weights around one.
    if not np.isfinite(mean_weight) or mean_weight <= 0.0:
        raise ValueError(f'Invalid mean weight: {mean_weight}')

    W_DATA = W_DATA / mean_weight  # First normalization preserves only relative sample importance.
    W_DATA = np.clip(W_DATA, w_min, w_max)

    # Clipping can move the mean away from 1; normalize and clip once more.
    W_DATA = W_DATA / (np.mean(W_DATA) + 1e-12)  # Re-center after clipping, which can shift the mean away from one.
    W_DATA = np.clip(W_DATA, w_min, w_max).astype(np.float32)

    msg1 = f'\tclass ratio  : -1={p_neg:.4f} +1={p_pos:.4f}'
    msg2 = f'\tclass weight : -1={w_neg:.4f} +1={w_pos:.4f}'
    msg3 = f'\tfinal weight : min={W_DATA.min():.4f} mean={W_DATA.mean():.4f} max={W_DATA.max():.4f}'

    console.print(Text(msg1, style=style2))
    console.print(Text(msg2, style=style2))
    console.print(Text(msg3, style=style2))

    return W_DATA, W_RET  # Return both the final training weights and the economic-return component.
##################################################################################
# m/mean_same/mean_diff/med_same/med_diff/dmean(diff-same)/dmed(diff-same)/cohend/auc/TXN

#   Errors on samples with larger weights affect the loss function more strongly.
#   A normal loss is roughly: total_loss = loss(sample_1) + loss(sample_2) + ... + loss(sample_N)
#   With weights: total_loss = w1 * loss(sample_1) + w2 * loss(sample_2) + ... + wN * loss(sample_N)
#   The weight array tells XGBoost:
#       “These samples are more important; make mistakes on them more costly.”
#   It is useful if data has class imbalance, rare events, transition zones, or return magnitudes that should influence training unequally.

# Give higher weight to samples whose indicator-vector neighborhood agrees with their label,
# and lower weight to samples whose neighborhood is ambiguous or contradictory.
# Metric  Weight meaning
# dmean   larger means different-label samples are farther than same-label samples
# dmed    robust version of dmean
# cohend  normalized class-separation strength
# auc     probability-like separation score
# TXN     transition-region penalty

#R_DATA
#Column     Use in weight?      Reason
#log        yes                 clean future return magnitude
#simple     optional            similar to log; mostly redundant
#diff       no / weak           raw price-scale dependent
#mfe        yes                 upside opportunity
#mae        yes                 downside risk/opportunity
#mfe_mae    optional            can represent reward-vs-pain
#barrier    yes                 TP/SL hit signal
#Close      no                  price level, not importance
