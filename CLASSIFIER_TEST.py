style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,)
##################################################################################
def ema_coefficients(N: int, Wilders: bool = False):
    import numpy as np
    if Wilders: alpha = 1.0 / N  # Wilder-style smoothing coefficient.
    else:       alpha = 2.0 / (N + 1)  # Standard EMA smoothing coefficient.
    coeffs = np.array([alpha * (1 - alpha)**k for k in range(N)])
    coeffs /= coeffs.sum()  # Normalize coefficients so their total weight equals one.
    return coeffs
##################################################################################
from dataclasses import dataclass, replace
import copy
@dataclass
class Position:
    state : int
    msg   : str
    CNT   : int
    DIR   : int
    ENTRY : float
    EXT   : float
    ONCE  : int
    def copy(self): return replace(self)  # Return an independent snapshot of the current position state.
##################################################################################
def APPLY_SL_TP(ASSET, PREDICT, sl1=0.02, tp1=0.05, tp2=0.005, CNT_S=0, CNT_T=0):
    import numpy as np
    h = ASSET['High'].to_numpy(dtype=float)
    l = ASSET['Low'].to_numpy(dtype=float)
    c = ASSET['Close'].to_numpy(dtype=float)

    PREDICT = np.asarray(PREDICT, dtype=np.int8)  # Enforce compact integer trading states.

    if len(c) != len(PREDICT): raise ValueError(f'ASSET and PREDICT length mismatch {len(c)} vs {len(PREDICT)}')

    n = len(c)
    cpPREDICT = np.zeros(n, dtype=np.int8)  # Stores the position sequence after SL/TP processing.

    pos = Position(msg = '', state = 0, CNT = 0, DIR = 0, ENTRY = 0.0, EXT = 0.0, ONCE  = 0)  # Initialize a flat position with no active cooldown.
    for i in range(n):
        pos = SL_TP(signal=PREDICT[i], pos_=pos, price=c[i], sl1=sl1, tp1=tp1,tp2=tp2, CNT_S=CNT_S, CNT_T=CNT_T)  # Apply stop-loss/take-profit state transitions.
        cpPREDICT[i] = pos.DIR

    return cpPREDICT
##################################################################################
def SL_TP(signal, pos_, price, sl1=0.02, tp1=0.05, tp2=0.005,CNT_S=0, CNT_T=0, ):
    import sys
# state stores the active direction when SL or TP is triggered
# DIR stores the current position direction
# signal != pos.state resets all cooldown counters
    pos = pos_.copy()  # Work on a copy so the input position object is not mutated directly.
    if signal  not in (-1, 0, 1): sys.exit('Wrong signal state')
    if pos.DIR not in (-1, 0, 1): sys.exit('Wrong position state')

    if pos.DIR ==  1 and pos.EXT < price: pos.EXT = price  # Track the highest favorable price for a long position.
    if pos.DIR == -1 and pos.EXT > price: pos.EXT = price  # Track the lowest favorable price for a short position.
    
    if pos.CNT <= 0:
        pos.CNT   = 0
        pos.state = 0
    
    if signal != pos.state and signal != pos.DIR:
        pos.msg   = f'Signal Forced to {signal} position'
        pos.state = 0
        pos.CNT   = 0
        pos.DIR   = signal
        pos.ENTRY = price if signal != 0 else 0.0  # Record entry price only when a directional position is opened.
        pos.EXT   = pos.ENTRY
        pos.ONCE  = 0;
    else:
        if   pos.CNT >  0: pos.CNT -= 1
        elif pos.DIR != 0:
            sl_price  = pos.ENTRY * (1.0 - sl1 * pos.DIR)  # Direction-aware stop-loss threshold.
            tp_price  = pos.ENTRY * (1.0 + tp1 * pos.DIR)  # Arms trailing take-profit after the initial profit target is reached.
            if (pos.DIR ==  1 and price >= tp_price): pos.ONCE = 1
            if (pos.DIR == -1 and price <= tp_price): pos.ONCE = 1
            
            tp_price = pos.EXT   * (1.0 - tp2 * pos.DIR)  # Trailing take-profit level measured from the best observed price.
            hit_sl   = (price <= sl_price) if (pos.DIR == 1) else (price >= sl_price)
            hit_tp   = (price <= tp_price) if (pos.DIR == 1) else (price >= tp_price)
            hit_tp   = hit_tp and pos.ONCE # TP can trigger only after ONCE was armed.
            if hit_sl or hit_tp:
                pos.msg   = 'SL' if hit_sl else 'TP'
                pos.state = pos.DIR
                pos.CNT   = CNT_S if hit_sl else CNT_T  # Apply the configured post-exit cooldown.
                pos.DIR   = 0
                pos.ENTRY = 0.0
                pos.EXT   = 0.0
                pos.ONCE  = 0
#   if pos.msg != '': print(msg)
    return pos
##################################################################################
def TEST_ALL(data_path, PRED_NAME, ASSET, allY, trn_idx, val_idx, _probs):
    import E_PERF
    import E_BENCH
    import matplotlib.pyplot as plt
    import TRADE_CLASSIC
    import os
    import sys
    import csv
    import numpy as np
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from rich.console import Console
    from rich.text import Text
    ################################################################################
    console = Console()
    msg0    = '\nfrom TEST_ALL function:'
    console.print(Text(msg0,style=style3))

    nDATA   = len(allY)
    nTRN    = len(trn_idx)
    nVAL    = len(val_idx)
    nTST    = nDATA-(nTRN+nVAL)  # Remaining samples are treated as the test partition.
  
    val_idx = np.array(val_idx).tolist()
    trn_idx = np.array(trn_idx).tolist()
    tam_idx = list(range(nDATA-nTST))
    all_idx = list(range(nDATA))
    
    val_idx_set = set(val_idx)
    trn_idx_set = set(trn_idx)
    tam_idx_set = set(tam_idx)
    all_idx_set = set(all_idx)
        
    tst_idx     = list(all_idx_set - trn_idx_set - val_idx_set)  # Derive test indices from samples unused by train/validation.
    arr_PRED    = [[None]*5 for _ in range(nDATA)]  # Output rows: split, index, raw probability, true label, final prediction.

    probs = _probs.copy()  # Preserve the caller's probability array.
    T1    = E_BENCH.get_best_threshold('TRN',allY[trn_idx],probs[trn_idx])  # Optimize classification thresholds on training data only.
#   T2    = E_BENCH.get_best_threshold('VAL',allY[val_idx],probs[val_idx])
#   T3    = E_BENCH.get_best_threshold('TAM',allY[tam_idx],probs[tam_idx])
#   T4    = E_BENCH.get_best_threshold('TST',allY[tst_idx],probs[tst_idx])
    thr_mcc, thr_acc, thr_bal, thr_prec, thr_rec, thr_f1, thr_auc, thr_scr = T1
    preds  = (probs >= thr_bal).astype(np.int8)  # Baseline predictions using the balanced-accuracy threshold.
    E_PERF.print_metric(f'thr_bal:{thr_bal:3f} TRAIN', allY[trn_idx], preds[trn_idx], probs[trn_idx], verbose=1)
    E_PERF.print_metric(f'thr_bal:{thr_bal:3f} VAL',   allY[val_idx], preds[val_idx], probs[val_idx], verbose=1)
    E_PERF.print_metric(f'thr_bal:{thr_bal:3f} TEST' , allY[tst_idx], preds[tst_idx], probs[tst_idx], verbose=1)
    #######################################################
    aLIM1, uLIM1, best_score1 = 0.03, 0.97, 0  # Extreme-confidence limits that bypass the softer decision logic.
    aLIM2, uLIM2, best_score2 = 0.35, 0.60, 0
    aLIM2, uLIM2, best_score2 = E_BENCH.get_threshold_TEST (probs, allY, trn_idx)  # Learn inner switching thresholds from training data.
#   aLIM2, uLIM2, best_score2 = E_BENCH.threshold_OPTIMIZER(probs,thr_acc, allY, trn_idx, data_path, aLIM1, uLIM1)
    print(f'aLIM1: {aLIM1:.3f}  uLIM1: {uLIM1:.3f}  best_score: {best_score1:.3f}')
    print(f'aLIM2: {aLIM2:.3f}  uLIM2: {uLIM2:.3f}  best_score: {best_score2:.3f}')

    sets  = {'TRN': trn_idx, 'VAL': val_idx, 'TST': tst_idx}
    stats = {key: {'correct': 0, 'wrong': 0, 'true': [], 'pred': []} for key in sets}
    LAST  = 1  # Initial persistent trading direction used by the hysteresis-style decision logic.
    CC    = True
    SMA_4 = 0.5
    SMA_1 = 0.5
    old   = 0.5
    raw_pred = 0.5
    Coeff1 = ema_coefficients(5, Wilders=False)  # Five-step EMA weights for slower probability context.
    Coeff2 = ema_coefficients(2, Wilders=False)  # Two-step EMA weights for short-term probability smoothing.
    
    O_0 = ASSET.Open.iloc[0]
    H_0 = ASSET.High.iloc[0]
    L_0 = ASSET.Low.iloc[0]
    C_0 = ASSET.Close.iloc[0]
    O_1, H_1, L_1, C_1 = O_0, H_0, L_0, C_0
    
    pos = Position(msg='', state=0, CNT=0, DIR=0, ENTRY=0.0, EXT=0.0, ONCE=0)  # Position state used by the per-sample SL/TP controller.
    
    for i in range(0,nDATA):
        if allY.ndim == 2: true_label = 1 if int(allY[i][0]) > 0 else -1
        else             : true_label = 1 if int(allY[i])    > 0 else -1
        Close = ASSET.Close.iloc[i]
        Open  = ASSET.Open.iloc[i]
        UP    = Close > (Open * 1.001)
        Down  = Close < (Open * 0.999)
        if i>2:
            SMA_1 = (Coeff2[0]*float(probs[i])+
                     Coeff2[1]*float(probs[i-1]))
        if i>5:
            SMA_4 = (Coeff1[0]*float(probs[i-1])+
                     Coeff1[1]*float(probs[i-2])+
                     Coeff1[2]*float(probs[i-3])+
                     Coeff1[3]*float(probs[i-4])+
                     Coeff1[4]*float(probs[i-5]))
        
        org_pred = float(probs[i])  # Preserve the model's original probability before rule-based filtering.
        raw_pred = np.round(SMA_1,3) # SMA_4 float(probs[i])
        raw_pred = np.round(org_pred,3)  # Current decision score; this assignment overrides the preceding smoothed value.
        CC       = (abs(SMA_4 - raw_pred) > 0.005) or False  # Require sufficient deviation from the slower probability context.

        if (aLIM1 < raw_pred < uLIM1):
            raw_pred = TRADE_CLASSIC.FILTER(data_path, nDATA=nDATA, idx=i, raw=raw_pred, last=LAST, online=False)  # Refine non-extreme model probabilities using the classical trading filter.
                
        if raw_pred > 0.5001 or raw_pred < 0.4999:
            if   (raw_pred >= uLIM1): pred_label =  1
            elif (raw_pred <= aLIM1): pred_label = -1
            elif (raw_pred >= uLIM2 and CC): pred_label =  1
            elif (raw_pred <= aLIM2 and CC): pred_label = -1
            else: pred_label = LAST  # Preserve the previous position inside the undecided threshold region.
        else: pred_label = LAST  # Keep the previous direction for a neutral probability.
        
        if   pred_label ==  1 and not UP   and not (org_pred > uLIM1): pred_label = LAST  # Reject weak long switches without upward candle confirmation.
        elif pred_label == -1 and not Down and not (org_pred < aLIM1): pred_label = LAST  # Reject weak short switches without downward candle confirmation.

        pos = SL_TP(signal=pred_label, pos_=pos, price=Close, sl1=0.005, tp1=0.03, tp2=0.005, CNT_S=6, CNT_T=3)  # Enforce exit thresholds and cooldown periods.
        pred_label  = pos.DIR
        LAST        = pred_label  # Carry the final position forward to the next sample.
        is_correct  = (pred_label == true_label)
        
        if   i in trn_idx_set: group = 'TRN'
        elif i in val_idx_set: group = 'VAL'
        else:  group = 'TST'
            
        stats[group]['correct'] += is_correct
        stats[group]['wrong']   += not is_correct
        stats[group]['true'].append(true_label)
        stats[group]['pred'].append(pred_label)

        arr_PRED[i] = [group, i, float(probs[i]), true_label, pred_label]  # Store both raw model output and post-processed trading prediction.
    #######################################################
    RAW_IDX = 2  # Column containing raw probabilities in the prediction output.
    PREC    = 5  # Decimal precision used when serializing raw probabilities.
    with open(PRED_NAME, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['TYPE', 'ID', 'RAW', 'TRUE', 'PREDICT'])  # Stable schema consumed by downstream evaluation utilities.
        for row in arr_PRED:
            row = list(row)              # Convert tuple/ndarray rows to a mutable list before formatting.
            row[RAW_IDX] = f'{row[RAW_IDX]:.{PREC}f}'
            writer.writerow(row)
    for key in ['TRN', 'VAL', 'TST']: E_PERF.print_metric  (key, stats[key]['true'],    stats[key]['pred'],verbose=1)
    return  # Confusion-matrix plotting below is currently unreachable.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for idx, key in enumerate(['TRN', 'VAL', 'TST']):
        cm = confusion_matrix(stats[key]['true'], stats[key]['pred'])
        ConfusionMatrixDisplay(cm, display_labels=['(-1)', '(+1)']).plot(ax=axes[idx], cmap='Blues', values_format='d', colorbar=False)
        axes[idx].set_title(f'{key} Confusion Matrix')
    fig.tight_layout()
#   fig.savefig(fname, dpi=150, bbox_inches='tight')
#   plt.close(fig)
    fig.show()
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
##################################################################################
