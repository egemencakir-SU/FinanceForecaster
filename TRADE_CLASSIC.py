import os
import numpy as np

style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def ReadTI(base_path='noPath',nDATA=0):
    from rich.console import Console
    from rich.text import Text
    console = Console()
    msg0    = '\nfrom ReadTI function:'
    console.print(Text(msg0,style=style3))

    online = ''#'online_'

    M_path = os.path.join(base_path, online + 'TI_MOMENT.csv')
    O_path = os.path.join(base_path, online + 'TI_OVERLAP.csv')
    R_path = os.path.join(base_path, online + 'TI_REST.csv')

    assert os.path.exists(M_path), 'TI_MOMENT.csv not found!'
    assert os.path.exists(O_path), 'TI_OVERLAP.csv not found!'
    assert os.path.exists(R_path), 'TI_REST.csv not found!'
#    console.print(Text(M_path,style=style2))
#    console.print(Text(O_path,style=style2))
#    console.print(Text(R_path,style=style2))
    # Read each header first so indicator columns can be selected by name.
    with open(M_path, 'r') as f: M_header = f.readline().strip()
    with open(O_path, 'r') as f: O_header = f.readline().strip()
    with open(R_path, 'r') as f: R_header = f.readline().strip()
    M_names = M_header.split('\t')
    O_names = O_header.split('\t')
    R_names = R_header.split('\t')
    
    df_1 = np.loadtxt(M_path, delimiter='\t', skiprows=1, dtype=np.float32)
    df_2 = np.loadtxt(O_path, delimiter='\t', skiprows=1, dtype=np.float32)
    df_3 = np.loadtxt(R_path, delimiter='\t', skiprows=1, dtype=np.float32)
    df_1 = df_1[-nDATA:,]  # Aligns momentum indicators to the most recent requested samples.
    df_2 = df_2[-nDATA:,]
    df_3 = df_3[-nDATA:,]
    return df_1, df_2, df_3, M_names, O_names, R_names
##################################################################################
from numba import njit
@njit(inline='always', fastmath=True)
def _all_finite_1d(a, start, end):  # Checks that a one-dimensional window contains only finite values.
    for k in range(start, end):
        if not np.isfinite(a[k]): return False
    return True
##################################################################################
@njit(inline='always', fastmath=True)
def _all_finite_2d_rows(A, start, end):  # Checks all indicator rows for finite values over the selected time window.
    # Checks every row over the half-open historical window [start:end).
    n0 = A.shape[0]
    for r in range(n0):
        row = A[r]
        for k in range(start, end):
            if not np.isfinite(row[k]): return False
    return True
##################################################################################
@njit(inline='always', fastmath=True)
def _all_finite_selected_rows(A, rows, start, end):
    # rows contains the selected indicator-row indices to validate.
    for j in range(rows.shape[0]):
        r = rows[j]
        row = A[r]
        for k in range(start, end):
            if not np.isfinite(row[k]): return False
    return True
##################################################################################
@njit(inline='always', fastmath=True)
def _finite(x): return np.isfinite(x)
##################################################################################
@njit(inline='always', fastmath=True)
def _safe_scalar(x, default=0.5):
    try: return float(x)
    except Exception: return float(default)
##################################################################################
@njit(inline='always', fastmath=True)
def _clip01(x):  # Clips a scalar trading signal to the valid [0,1] range.
    if x < 0.0: return 0.0
    if x > 1.0: return 1.0
    return x
##################################################################################
@njit(cache=True, fastmath=True)
def MASTER_STRATEGY_FILTER(idx, SIGNAL, LAST, AVGPRICE, Close, Volume,  # Combines oscillator, trend, volatility, volume, and momentum rules into one strategy filter.
                           WILLR_all, RSI_all, ma_matrix, vol_matrix, mom_matrix,
                           delta=0.01, is_trn_5=0):
    if idx < 6 or idx >= Close.shape[0]: return 0.5  # Returns a neutral signal when insufficient history exists or the index is invalid.
    eps   = 1e-12
    batch = 5
    
    start = idx - batch
    end   = idx + 1   # Includes the current sample in the finite-value validation window.
    # Validate the price and volume window before using any strategy rule.
    if (not _all_finite_1d(Close,    start, end) or
        not _all_finite_1d(AVGPRICE, start, end) or
        not _all_finite_1d(Volume,   start, end)):
        print('price/volume')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    # Validate every RSI and Williams %R series over the active window.
    if (not _all_finite_2d_rows(RSI_all,   start, end) or
        not _all_finite_2d_rows(WILLR_all, start, end)):
        print('RSI/WILLR')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    # Validate every moving-average series over the active window.
    if not _all_finite_2d_rows(ma_matrix, start, end):
        print('MA window')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    # vol/mom: you can check only the rows you actually use mom_matrix rows 0..13
    for r in range(14):
        row = mom_matrix[r]
        for k in range(start, end):
            if not np.isfinite(row[k]):
                print('vol/mom')
                return 0.5
    # vol_matrix rows 1,2,3,4,5,7
    for rr in (1, 2, 3, 4, 5, 7):
        row = vol_matrix[rr]
        for k in range(start, end):
            if not np.isfinite(row[k]):
                print('vol_matrix')
                return 0.5
    # Validate matrix dimensions and required indicator-row counts using Numba-friendly checks.
    if ma_matrix.ndim != 2 or mom_matrix.ndim != 2 or vol_matrix.ndim != 2:
        print('ma_matrix')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    if mom_matrix.shape[0] < 14 or vol_matrix.shape[0] < 8 or ma_matrix.shape[0] < 1:
        print('mom_matrix')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.

    ADX_VAL = mom_matrix[4, idx]
    if not _finite(ADX_VAL):
        print('ADX_VAL')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    ########################################################################
    BUY = 0.0
    SEL = 0.0
    HLD = 0.0

    # --- 0) Classify the current market regime from ADX. ---
    TRENDING = (ADX_VAL > 25.0)  # Classifies ADX above 25 as a trending regime.
    weight = 0.5 if TRENDING else 1.0  # Reduces contrarian oscillator influence during strong trends.
    ####################################################################################################
    # --- 1) Generate oscillator votes from five-step RSI and Williams %R context. ---
    R_HIGH = 85.0 if TRENDING else 70.0
    R_LOW  = 25.0 if TRENDING else 30.0

    W_LOW  = -85.0 if TRENDING else -80.0
    W_HIGH = -15.0 if TRENDING else -20.0

    R_std  , W_std   = 0.200, 0.200
    R_slope, W_slope = 0.010, 0.010

    n_rsi = RSI_all.shape[0]
    for i in range(n_rsi):
        if idx < batch: continue  # skip if not enough history
        rsi = RSI_all[i]
        mean = np.mean(rsi[idx-batch:idx])
        std  = np.std (rsi[idx-batch:idx])
        prev   = rsi[idx-1]
        cur    = rsi[idx]
        slope  = cur - prev

        if SIGNAL > 0.5 and LAST < 0.5 and cur > R_HIGH: HLD += 1  # SHORT -> LONG
        if SIGNAL < 0.5 and LAST > 0.5 and cur < R_LOW : HLD += 1  # LONG  -> SHORT
        if abs(cur - mean) < R_std * std or abs(slope) < R_slope: HLD += 1
        
        if prev > mean - std and cur < mean - std and slope < 0: BUY += 1 * weight  # Adds a regime-weighted contrarian buy vote from RSI.
        if prev < mean + std and cur > mean + std and slope > 0: SEL += 1 * weight  # Adds a regime-weighted contrarian sell vote from RSI.

    n_w = WILLR_all.shape[0]
    for i in range(n_w):
        if idx < batch: continue
        willr = WILLR_all[i]
        mean = np.mean(willr[idx-batch:idx])
        std  = np.std (willr[idx-batch:idx])
        prev   = willr[idx-1]
        cur    = willr[idx]
        slope  = cur - prev

        if SIGNAL > 0.5 and LAST < 0.5 and cur < W_LOW : HLD += 1
        if SIGNAL < 0.5 and LAST > 0.5 and cur > W_HIGH: HLD += 1
        if abs(cur - mean) < W_std * std or abs(slope) < W_slope: HLD += 1
        
        if prev > mean - std and cur < mean - std and slope < 0: BUY += 1 * weight  # Adds a regime-weighted contrarian buy vote from RSI.
        if prev < mean + std and cur > mean + std and slope > 0: SEL += 1 * weight  # Adds a regime-weighted contrarian sell vote from RSI.
    ####################################################################################################
    # --- 2) Evaluate trend continuity and moving-average crossover confirmation. ---
    price_now  = 0.5 * (Close[idx    ] + AVGPRICE[idx])  # Uses the midpoint of close and average price for trend-filter comparisons.
    price_prev = 0.5 * (Close[idx - 1] + AVGPRICE[idx - 1])

    global_U = 0
    global_D = 0
    max_STD  = 7.00
    min_STD  = 0.10

    n_ma = ma_matrix.shape[0]
    for i in range(n_ma):
        ma = ma_matrix[i]
        ma_now  = ma[idx]
        ma_prev = ma[idx - 1]
        ma_2ago = ma[idx - 2]
        ma_3ago = ma[idx - 3]

        slope_now    = ma_now - ma_prev
        acceleration = (ma_now - ma_prev) - (ma_prev - ma_2ago)  # Measures the change in moving-average slope.
        deviation    = abs(price_now - ma_now)
        std          = np.std (ma[idx - 5:idx])

        crossed_above = (price_prev < ma_prev) and (price_now > ma_now)
        crossed_below = (price_prev > ma_prev) and (price_now < ma_now)
        U_consistent  = (ma_3ago < ma_2ago) and (ma_2ago < ma_prev) and (ma_prev < ma_now)
        D_consistent  = (ma_3ago > ma_2ago) and (ma_2ago > ma_prev) and (ma_prev > ma_now)

        if U_consistent: global_U += 1
        if D_consistent: global_D += 1

        if crossed_above and (slope_now > 0.0) and (acceleration > 0.0) and U_consistent: BUY += 1.0 * weight
        if crossed_below and (slope_now < 0.0) and (acceleration < 0.0) and D_consistent: SEL += 1.0 * weight

        # Add hold votes when price is either excessively far from or too close to a moving average.
        if deviation > (max_STD * std): HLD += 1.0
        if deviation < (min_STD * std): HLD += 1.0

    threshold = 3
    t75 = int(n_ma * 0.75)
    if t75 > threshold: threshold = t75

    if global_U >= threshold: BUY += 1.0  # Adds a buy vote when a sufficiently large share of moving averages trend upward.
    if global_D >= threshold: SEL += 1.0  # Adds a sell vote when a sufficiently large share of moving averages trend downward.
    ####################################################################################################
    # --- 3) Apply volatility, Bollinger-band, and volume-confirmation rules. ---
    if is_trn_5 == 1:
        min_BB_W        = 0.01
        vol_min         = 0.005
        vol_max         = 0.05
        min_BB_W_VETO   = min_BB_W
        vol_min_VETO    = vol_min * 0.2
        vol_max_VETO    = vol_max * 1.2
        min_ADX_VETO    = 25
    else:
        min_BB_W        = 0.01
        vol_min         = 0.005
        vol_max         = 0.05
        min_BB_W_VETO   = min_BB_W * 0.25
        vol_min_VETO    = vol_min * 0.2
        vol_max_VETO    = vol_max * 1.2
        min_ADX_VETO    = 25

    AD     = vol_matrix[1]
    OBV    = vol_matrix[2]
    NATR   = vol_matrix[3]
    TRANGE = vol_matrix[4]
    BB_U   = vol_matrix[5]
    BB_L   = vol_matrix[7]

    BB_W_ratio = (BB_U[idx] - BB_L[idx]) / max(price_now, eps)  # Measures Bollinger-band width relative to current price.
    TR_ratio   = TRANGE[idx] / max(price_now, eps)
    NATR_val   = (NATR[idx] / 100.0)  # Converts NATR from percent units to a decimal volatility ratio.

    # Hard vetoes immediately neutralize signals in unsuitable volatility regimes.
    if (BB_W_ratio < min_BB_W_VETO) and (ADX_VAL < min_ADX_VETO):
#        print('Hard veto: BB_W_ratio < min_BB_W_VETO', BB_W_ratio, min_BB_W_VETO)
#        print('Hard veto: ADX_VAL < min_ADX_VETO', ADX_VAL, min_ADX_VETO)
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    if (TR_ratio > vol_max) or  (NATR_val > vol_max):
#        print('Hard veto: Tr_ratio > vol_max_VETO', TR_ratio, vol_max_VETO)
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    if (TR_ratio < vol_min_VETO) and (NATR_val < vol_min_VETO):
#        print('Hard veto: TR_ratio < vol_min_VETO', TR_ratio, vol_min_VETO)
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.

    # Soft volatility conditions accumulate hold votes instead of returning immediately.
    if BB_W_ratio < min_BB_W: HLD += 1.0
    if TR_ratio < vol_min: HLD += 1.0
    if TR_ratio > vol_max: HLD += 1.0
    # Penalize Bollinger breakouts that are not confirmed by OBV direction.
    if (price_now > BB_U[idx]) and (OBV[idx] <= OBV[idx - 1]): HLD += 1.0
    if (price_now < BB_L[idx]) and (OBV[idx] >= OBV[idx - 1]): HLD += 1.0
    # Reward price moves confirmed jointly by accumulation/distribution and OBV.
    if (price_now > price_prev) and (AD[idx] > AD[idx - 1]) and (OBV[idx] > OBV[idx - 1]): BUY += 1.0
    if (price_now < price_prev) and (AD[idx] < AD[idx - 1]) and (OBV[idx] < OBV[idx - 1]): SEL += 1.0
    ####################################################################################################
    # --- 4) Add momentum-based hold, buy, and sell evidence. ---
    for k in range(4):
        cci0 = mom_matrix[k, idx]
        cci1 = mom_matrix[k, idx - 1]

        if abs(cci0) < 20.0: HLD += 1.0
        if (cci0 >  100.0) and (cci0 > cci1): BUY += 0.5
        if (cci0 < -100.0) and (cci0 < cci1): SEL += 0.5

    ADXR     = mom_matrix[ 5, idx]
    MFI      = mom_matrix[ 6, idx]
    DX       = mom_matrix[ 7, idx]
    SK0      = mom_matrix[ 8, idx]
    SK1      = mom_matrix[ 8, idx - 1]
    SD0      = mom_matrix[ 9, idx]
    SD1      = mom_matrix[ 9, idx - 1]
    MACD0    = mom_matrix[10, idx]
    MACD1    = mom_matrix[10, idx - 1]
    MACD_S0  = mom_matrix[11, idx]
    MACD_S1  = mom_matrix[11, idx - 1]
    AROON_D  = mom_matrix[12, idx]
    AROON_U  = mom_matrix[13, idx]

    if (MFI > 48.0) and (MFI < 52.0): HLD += 1.0
    if DX < 10.0: HLD += 1.0
    if ADX_VAL < 15.0: HLD += 1.0
    if abs(ADX_VAL - ADXR)  > 20.0: HLD += 1.0
    if abs(MACD0 - MACD_S0) < 0.01: HLD += 1.0

    # Treat simultaneously weak Aroon Up/Down values as a ranging-market hold condition.
    if (AROON_U < 30.0) and (AROON_D < 30.0): HLD += 1.0
    # Reward MACD crossovers, with extra weight when confirmed by the zero line.
    if (MACD1 < MACD_S1) and (MACD0 > MACD_S0): BUY += 1.0 + (0.5 if MACD0 > 0.0 else 0.0)
    if (MACD1 > MACD_S1) and (MACD0 < MACD_S0): SEL += 1.0 + (0.5 if MACD0 < 0.0 else 0.0)
    # Add directional votes from stochastic %K/%D crossovers.
    if (SK1 < SD1) and (SK0 > SD0): BUY += 1.0
    if (SK1 > SD1) and (SK0 < SD0): SEL += 1.0
    # Add directional votes when Aroon strongly favors one trend direction.
    if (AROON_U > 70.0) and (AROON_D < 30.0): BUY += 1.0
    if (AROON_D > 70.0) and (AROON_U < 30.0): SEL += 1.0

    # --- 5) Convert accumulated evidence into the final bounded model signal. ---
    if (BUY > 2.0) and (SEL > 2.0): HLD += 10.0  # Strongly penalizes simultaneous high-confidence buy and sell evidence.
    if HLD > 10.0:
#        print('HLD > 20.0', HLD)
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.

    s_in = _safe_scalar(SIGNAL, default=0.5)
    out = s_in + (BUY - SEL) * delta  # Adjusts the model probability by the net strategy-vote imbalance.
    if not _finite(out):
        print('_finite(out)')
        return 0.5  # Returns the neutral state when a hard strategy veto is triggered.
    return float(_clip01(out))  # Returns the final strategy-adjusted signal within [0,1].
##################################################################################
def FILTER_RW(idx,SIGNAL,LAST, WILLR_all,RSI_all, delta=0.0, dir = 'TRN_DATA_15'):
    dir = 'TRN_DATA_15'
    assert idx >= 5, 'Need at least 5 past points for std/slope computation'
    BUY       = 0
    SELL      = 0
    HOLD      = 0
                                
    for rsi in RSI_all:
        R_slice = rsi[idx-5:idx]
        R_mean  = np.mean(R_slice)
        R_std   = np.std (R_slice)
        prev    = rsi[idx-1]
        cur     = rsi[idx]
        slope   = cur - prev
    
        HOLD += (cur <  15 or cur > 85) # standart 70 30   15 85
        HOLD += (abs(cur - R_mean) < 0.1 * R_std and abs(slope) < 0.1)
        
        BUY  += (prev > (R_mean - R_std) and cur < R_mean - R_std and slope < 0)
        SELL += (prev < (R_mean + R_std) and cur > R_mean + R_std and slope > 0)
    
    for willr in WILLR_all:
        W_slice = willr[idx-5:idx]
        W_mean  = np.mean(W_slice)
        W_std   = np.std (W_slice)
        prev    = willr[idx-1]
        cur     = willr[idx]
        slope   = cur - prev

        HOLD += (cur < -95 or cur > -5) # standart -20 -80 -95 -5
        HOLD += (abs(cur - W_mean) < 0.1 * W_std and abs(slope) < 0.1)

        BUY  += (prev > W_mean - W_std and cur < W_mean - W_std and slope < 0)
        SELL += (prev < W_mean + W_std and cur > W_mean + W_std and slope > 0)
    
    if HOLD >= 4: return 0.5
    else: return float(np.clip(SIGNAL + (BUY - SELL) * delta, 0.0, 1.0))
##################################################################################
def FILTER_MA(idx, SIGNAL,LAST, Close, AVGPRICE, ma_series, delta=0.0, dir = 'TRN_DATA_15'):
    dir = 'TRN_DATA_15'
    assert idx  >= 5, 'At least 5 past points required'
    BUY          = 0
    SELL         = 0
    HOLD         = 0
    price_now    = 0.5 * (Close[idx] + AVGPRICE[idx])
    price_prev   = 0.5 * (Close[idx-1] + AVGPRICE[idx-1])
    price_now    = Close[idx]
    price_prev   = Close[idx-1]
    global_up    = 0
    global_down  = 0

    for ma in ma_series:
        ma_now  = ma[idx]
        ma_prev = ma[idx-1]
        ma_2ago = ma[idx-2]
        ma_3ago = ma[idx-3]

        slope_now     = ma_now - ma_prev
        acceleration  = ma_now - ma_2ago
        flat          = abs(slope_now) < 0.005
        deviation     = abs(price_now - ma_now)
        ma_std        = np.std(ma[idx-5:idx])
        crossed_above = price_prev < ma_prev and price_now > ma_now
        crossed_below = price_prev > ma_prev and price_now < ma_now
        U_consistent  = ma_3ago < ma_2ago < ma_prev < ma_now
        D_consistent  = ma_3ago > ma_2ago > ma_prev > ma_now

        if   ma[idx-3] < ma[idx-2] < ma[idx-1] < ma[idx]: global_up   += 1
        elif ma[idx-3] > ma[idx-2] > ma[idx-1] > ma[idx]: global_down += 1

        HOLD += (global_up > 0 and global_down > 0)
        HOLD += (deviation > 5.0 * ma_std)
        HOLD += (deviation < 0.2 * ma_std and flat)
        
        BUY  +=(global_up   >= 6)
        SELL +=(global_down >= 6)
        BUY  +=(crossed_above and slope_now > 0 and acceleration > 0 and U_consistent)
        SELL +=(crossed_below and slope_now < 0 and acceleration < 0 and D_consistent)
    
    if HOLD >= 6: return 0.5
    else: return float(np.clip(SIGNAL + (BUY - SELL) * delta, 0.0, 1.0))
##################################################################################
def FILTER_VOL(idx, SIGNAL,LAST, Close, AVGPRICE, Volume, vol_series, delta=0.0, dir = 'TRN_DATA_15'):
    dir = 'TRN_DATA_15'
    assert idx >= 5, 'At least 5 past points required'
    AD_OSC = vol_series[0]
    AD     = vol_series[1]
    OBV    = vol_series[2]
    NATR   = vol_series[3]
    TRANGE = vol_series[4]
    BB_UP  = vol_series[5]
    BB_MID = vol_series[6]
    BB_LOW = vol_series[7]

    BUY  = 0
    SELL = 0
    HOLD = 0
    global_U = 0
    global_D = 0
    price_now   = 0.5 * (Close[idx] + AVGPRICE[idx])
    price_prev  = 0.5 * (Close[idx-1] + AVGPRICE[idx-1])
    price_ref   = AVGPRICE[idx]
    breakout_conflict = False
    
    if dir == 'TRN_DATA_15'  or dir == 'TRN_DATA_15_org'  : min_slope, min_bb_width, min_bb_del = 10.0, 0.030, 0.002
    if dir == 'TRN_DATA_5_15'or dir == 'TRN_DATA_5_15_org': min_slope, min_bb_width, min_bb_del = 10.0, 0.030, 0.002
    if dir == 'TRN_DATA_5'   or dir == 'TRN_DATA_5_org'   : min_slope, min_bb_width, min_bb_del = 10.0, 0.001, 0.0005
    # --- Bollinger Band width check ---
    bb_width  = (BB_UP[idx] - BB_LOW[idx]) / price_ref if price_ref != 0 else 0
    bb_del    = abs(price_now  - BB_MID[idx]) / price_ref if price_ref != 0 else 0
    
    BUY  += (price_now > BB_MID[idx] and price_prev < BB_MID[idx])  # upward cross over mid-band
    SELL += (price_now < BB_MID[idx] and price_prev > BB_MID[idx])  # downward cross over mid-band
    
    breakout_conflict = (price_now > BB_UP [idx] and OBV[idx] > OBV[idx-1]) or \
                        (price_now < BB_LOW[idx] and OBV[idx] < OBV[idx-1])

    HOLD += (bb_del   < min_bb_del)
    HOLD += (bb_width < min_bb_width)
    HOLD += (breakout_conflict)
    # --- Volume trend confirmation ---
    vol_series = [AD, OBV]
    for vol in vol_series:
        slope_now       = vol[idx  ] - vol[idx-1]
        slope_prev      = vol[idx-1] - vol[idx-2]
        acceleration    = slope_now - slope_prev
        consistent_up   = vol[idx-3] < vol[idx-2] < vol[idx-1] < vol[idx]
        consistent_down = vol[idx-3] > vol[idx-2] > vol[idx-1] > vol[idx]
        
        HOLD += (abs(slope_now) < min_slope)
        global_U += consistent_up
        global_D += consistent_down
        
    BUY  += int(global_U >= 2)
    SELL += int(global_D >= 2)
    HOLD += int(global_U > 0 and global_D > 0)
    HOLD += int(BUY > 1 and SELL > 1)
    # --- Raw Volume fluctuation (spike/collapse) ---
    vol_slice = Volume[idx-5:idx]
    vol_mean  = np.mean(vol_slice)
    vol_now   = Volume[idx]
    HOLD     += (vol_now < vol_mean * 0.1)

    # --- Volatility zone filtering (normalized) ---
    if dir == 'TRN_DATA_15'  or dir == 'TRN_DATA_15_org'  : volatility_min, volatility_max = 0.003, 0.1
    if dir == 'TRN_DATA_5_15'or dir == 'TRN_DATA_5_15_org': volatility_min, volatility_max = 0.003, 0.1
    if dir == 'TRN_DATA_5'   or dir == 'TRN_DATA_5_org'   : volatility_min, volatility_max = 0.001, 0.05
    
    norm_tr  = TRANGE[idx] / price_ref if price_ref != 0 else 0 # FARK/FIYAT
    natr_val = NATR[idx]   / 100.0

    HOLD += (norm_tr < volatility_min or natr_val < volatility_min)
    HOLD += (norm_tr > volatility_max or natr_val > volatility_max)
    
#    output_line = 'FILTER_VOL (HOLD)\t' + str(int(HOLD))
#    print(output_line)
    if HOLD >= 3: return 0.5
    else: return float(np.clip(SIGNAL + (BUY - SELL) * delta * 0.5, 0.0, 1.0))
##################################################################################
def FILTER_MOM(idx, SIGNAL,LAST, Close, AVGPRICE, Volume, mom_series, delta=0.0, dir = 'TRN_DATA_15'):
    dir = 'TRN_DATA_15'
    assert idx >= 3, 'At least 3 past points required'

    CCI0   = mom_series[0]
    CCI1   = mom_series[1]
    CCI2   = mom_series[2]
    CCI3   = mom_series[3]
    ADX    = mom_series[4]
    ADXR   = mom_series[5]
    MFI    = mom_series[6]
    DX     = mom_series[7]
    SLOW_K = mom_series[8]
    SLOW_D = mom_series[9]
    MACD   = mom_series[0]
    MACD_S = mom_series[10]
    AROON_DOWN = mom_series[11]
    AROON_UP   = mom_series[12]
    
    BUY  = 0
    SELL = 0
    HOLD = 0
    price_now   = 0.5 * (Close[idx] + AVGPRICE[idx])
    price_prev  = 0.5 * (Close[idx-1] + AVGPRICE[idx-1])
    price_now   = Close[idx]
    price_prev  = Close[idx-1]
    
    HOLD += (abs(CCI0[idx]) < 20)  # low CCI values → market indecision
    HOLD += (abs(CCI1[idx]) < 20)  # low CCI values → market indecision
    HOLD += (abs(CCI2[idx]) < 20)  # low CCI values → market indecision
    HOLD += (abs(CCI3[idx]) < 20)  # low CCI values → market indecision
    HOLD += (MFI [idx] > 49 and MFI[idx] < 51)  # neutral MFI zone
    HOLD += (DX  [idx] < 10)
    HOLD += (ADX [idx] < 10)
    HOLD += (abs(ADX [idx] - ADXR  [idx]) > 20  )  # inconsistent trend strength
    HOLD += (abs(MACD[idx] - MACD_S[idx]) < 0.01)  # low divergence → unclear signal
    HOLD += (AROON_UP[idx] < 15 and AROON_DOWN[idx] < 15)  # weak or no trend
    
#    output_line = 'FILTER_MOM (HOLD)\t' + str(int(HOLD))
#    print(output_line)
    if HOLD >= 6:  return 0.5
    
    # --- ADX / ADXR / DX: Trend Strength ---
    BUY  += (ADX [idx] > 20 and ADX [idx] > ADX [idx-1])
    SELL += (ADX [idx] > 20 and ADX [idx] < ADX [idx-1])
    BUY  += (ADXR[idx] > 20 and ADXR[idx] > ADXR[idx-1])
    SELL += (ADXR[idx] > 20 and ADXR[idx] < ADXR[idx-1])
    # --- MACD Crossover ---
#   BUY  += (MACD[idx-1] < MACD_S[idx-1] and MACD[idx] > MACD_S[idx])
#   SELL += (MACD[idx-1] > MACD_S[idx-1] and MACD[idx] < MACD_S[idx])
    # --- Stochastic Crossover ---
    BUY  += (SLOW_K[idx-1] < SLOW_D[idx-1] and SLOW_K[idx] > SLOW_D[idx])
    SELL += (SLOW_K[idx-1] > SLOW_D[idx-1] and SLOW_K[idx] < SLOW_D[idx])
    # --- AROON Trend Strength ---
    BUY  += (AROON_UP[idx] > 70 and AROON_DOWN[idx] < 30)
    SELL += (AROON_UP[idx] < 30 and AROON_DOWN[idx] > 70)
    # --- MFI (Money Flow Index) ---
    BUY  += (MFI[idx] < 10)
    SELL += (MFI[idx] > 90)
    # --- CCI Multi-timeframe Reversal Check ---
    CCI_series = [CCI0, CCI1, CCI2, CCI3]
    cci_buy    = 0
    cci_sell   = 0
    for cci in CCI_series:
        if   cci[idx-1] < -100 and cci[idx] > cci[idx-1]: cci_buy  += 1
        elif cci[idx-1] >  100 and cci[idx] < cci[idx-1]: cci_sell += 1
        
    BUY  += (cci_buy  >= 2)
    SELL += (cci_sell >= 2)

    return float(np.clip(SIGNAL + (BUY - SELL) * delta, 0.0, 1.0))
##################################################################################
def FILTER(base_path='noPath',nDATA=0, idx = 5, raw = 0.5, last = 0.5,online=False):
    import numpy as np
    import os
    
    if idx < 5: return raw

    if not hasattr(FILTER, 'initialized') or online:
        from rich.console import Console
        from rich.text import Text
        console = Console()
    
        FILTER.initialized = True  # Caches loaded indicator data so repeated offline calls avoid re-reading the files.
        FILTER.dir         = os.path.basename(base_path)
#        console.print(Text(FILTER.dir,style=style2))

        TI_MOM, TI_OVR, TI_RST, names_MOM, names_OVR, names_RST = ReadTI(base_path,nDATA)
#        print(f'TI_MOM: {TI_MOM.shape}')
#        print(f'TI_OVR: {TI_OVR.shape}')
#        print(f'TI_RST: {TI_RST.shape}')
        
        assert 'WILLR0' in names_MOM, 'WILLR0 not found in names_MOM'
        assert 'WILLR1' in names_MOM, 'WILLR1 not found in names_MOM'
        assert 'WILLR2' in names_MOM, 'WILLR2 not found in names_MOM'
        assert 'WILLR3' in names_MOM, 'WILLR3 not found in names_MOM'
        assert 'RSI0'   in names_MOM, 'RSI0   not found in names_MOM'
        assert 'RSI1'   in names_MOM, 'RSI1   not found in names_MOM'
        assert 'RSI2'   in names_MOM, 'RSI2   not found in names_MOM'
        assert 'RSI3'   in names_MOM, 'RSI3   not found in names_MOM'
        FILTER.WILLR0  = TI_MOM[:, names_MOM.index('WILLR0')]
        FILTER.WILLR1  = TI_MOM[:, names_MOM.index('WILLR1')]
        FILTER.WILLR2  = TI_MOM[:, names_MOM.index('WILLR2')]
        FILTER.WILLR3  = TI_MOM[:, names_MOM.index('WILLR3')]
        FILTER.RSI0    = TI_MOM[:, names_MOM.index('RSI0')]
        FILTER.RSI1    = TI_MOM[:, names_MOM.index('RSI1')]
        FILTER.RSI2    = TI_MOM[:, names_MOM.index('RSI2')]
        FILTER.RSI3    = TI_MOM[:, names_MOM.index('RSI3')]

        assert 'Close'    in names_OVR, 'Close    not found in names_OVR'
        assert 'AVGPRICE' in names_OVR, 'AVGPRICE not found in names_OVR'
        assert 'EMA0'     in names_OVR, 'EMA0     not found in names_OVR'
        assert 'EMA1'     in names_OVR, 'EMA1     not found in names_OVR'
        assert 'EMA2'     in names_OVR, 'EMA2     not found in names_OVR'
        assert 'EMA3'     in names_OVR, 'EMA3     not found in names_OVR'
        assert 'SMA0'     in names_OVR, 'SMA0     not found in names_OVR'
        assert 'SMA1'     in names_OVR, 'SMA1     not found in names_OVR'
        assert 'SMA2'     in names_OVR, 'SMA2     not found in names_OVR'
        assert 'SMA3'     in names_OVR, 'SMA3     not found in names_OVR'
        assert 'DEMA'     in names_OVR, 'DEMA     not found in names_OVR'
        assert 'TEMA'     in names_OVR, 'TEMA     not found in names_OVR'
        assert 'KAMA'     in names_OVR, 'KAMA     not found in names_OVR'
        assert 'WMA'      in names_OVR, 'WMA      not found in names_OVR'
        assert 'TRIMA'    in names_OVR, 'TRIMA    not found in names_OVR'
        assert 'T3'       in names_OVR, 'T3       not found in names_OVR'
        FILTER.Close    = TI_OVR[:, names_OVR.index('Close')]
        FILTER.AVGPRICE = TI_OVR[:, names_OVR.index('AVGPRICE')]
        FILTER.EMA0     = TI_OVR[:, names_OVR.index('EMA0')]
        FILTER.EMA1     = TI_OVR[:, names_OVR.index('EMA1')]
        FILTER.EMA2     = TI_OVR[:, names_OVR.index('EMA2')]
        FILTER.EMA3     = TI_OVR[:, names_OVR.index('EMA3')]
        FILTER.SMA0     = TI_OVR[:, names_OVR.index('SMA0')]
        FILTER.SMA1     = TI_OVR[:, names_OVR.index('SMA1')]
        FILTER.SMA2     = TI_OVR[:, names_OVR.index('SMA2')]
        FILTER.SMA3     = TI_OVR[:, names_OVR.index('SMA3')]
        FILTER.DEMA     = TI_OVR[:, names_OVR.index('DEMA')]
        FILTER.TEMA     = TI_OVR[:, names_OVR.index('TEMA')]
        FILTER.KAMA     = TI_OVR[:, names_OVR.index('KAMA')]
        FILTER.WMA      = TI_OVR[:, names_OVR.index('WMA')]
        FILTER.TRIMA    = TI_OVR[:, names_OVR.index('TRIMA')]
        FILTER.T3       = TI_OVR[:, names_OVR.index('T3')]
        
#       assert 'Close'    in names_RST, 'Close    not found in names_RST'
        assert 'Volume'   in names_RST, 'Volume   not found in names_RST'
#       assert 'AVGPRICE' in names_OVR, 'AVGPRICE not found in names_OVR'
        assert 'AD_OSC'   in names_RST, 'AD_OSC   not found in names_RST'
        assert 'AD'       in names_RST, 'AD       not found in names_RST'
        assert 'OBV'      in names_RST, 'OBV      not found in names_RST'
        assert 'NATR'     in names_RST, 'NATR     not found in names_RST'
        assert 'TRANGE'   in names_RST, 'TRANGE   not found in names_RST'
        assert 'BB_UP'    in names_OVR, 'BB_UP    not found in names_OVR'
        assert 'BB_MID'   in names_OVR, 'BB_MID   not found in names_OVR'
        assert 'BB_LOW'   in names_OVR, 'BB_LOW   not found in names_OVR'
#       FILTER.Close    = TI_RST[:, names_RST.index('Close')]
        FILTER.Volume   = TI_RST[:, names_RST.index('Volume')]
#       FILTER.AVGPRICE = TI_OVR[:, names_OVR.index('AVGPRICE')]
        FILTER.AD_OSC   = TI_RST[:, names_RST.index('AD_OSC')]
        FILTER.AD       = TI_RST[:, names_RST.index('AD')]
        FILTER.OBV      = TI_RST[:, names_RST.index('OBV')]
        FILTER.NATR     = TI_RST[:, names_RST.index('NATR')]
        FILTER.TRANGE   = TI_RST[:, names_RST.index('TRANGE')]
        FILTER.BB_UP    = TI_OVR[:, names_OVR.index('BB_UP')]
        FILTER.BB_MID   = TI_OVR[:, names_OVR.index('BB_MID')]
        FILTER.BB_LOW   = TI_OVR[:, names_OVR.index('BB_LOW')]

#       assert 'Close'      in names_MOM, 'Close      not found in names_MOM'
#       assert 'Volume'     in names_MOM, 'Volume     not found in names_MOM'
#       assert 'AVGPRICE'   in names_OVR, 'AVGPRICE   not found in names_OVR'
        assert 'ADX'        in names_MOM, 'ADX        not found in names_MOM'
        assert 'ADXR'       in names_MOM, 'ADXR       not found in names_MOM'
        assert 'MFI'        in names_MOM, 'MFI        not found in names_MOM'
        assert 'DX'         in names_MOM, 'DX         not found in names_MOM'
        assert 'SLOW_K'     in names_MOM, 'SLOW_K     not found in names_MOM'
        assert 'SLOW_D'     in names_MOM, 'SLOW_D     not found in names_MOM'
        assert 'MACD'       in names_MOM, 'MACD       not found in names_MOM'
        assert 'MACD_S'     in names_MOM, 'MACD_S     not found in names_MOM'
        assert 'AROON_DOWN' in names_MOM, 'AROON_DOWN not found in names_MOM'
        assert 'AROON_UP'   in names_MOM, 'AROON_UP   not found in names_MOM'
        assert 'CCI0'       in names_MOM, 'CCI0       not found in names_MOM'
        assert 'CCI1'       in names_MOM, 'CCI1       not found in names_MOM'
        assert 'CCI2'       in names_MOM, 'CCI2       not found in names_MOM'
        assert 'CCI3'       in names_MOM, 'CCI3       not found in names_MOM'
#       FILTER.Close      = TI_MOM[:, names_MOM.index('Close')]
#       FILTER.Volume     = TI_MOM[:, names_MOM.index('Volume')]
#       FILTER.AVGPRICE   = TI_OVR[:, names_OVR.index('AVGPRICE')]
        FILTER.ADX        = TI_MOM[:, names_MOM.index('ADX')]
        FILTER.ADXR       = TI_MOM[:, names_MOM.index('ADXR')]
        FILTER.MFI        = TI_MOM[:, names_MOM.index('MFI')]
        FILTER.DX         = TI_MOM[:, names_MOM.index('DX')]
        FILTER.SLOW_K     = TI_MOM[:, names_MOM.index('SLOW_K')]
        FILTER.SLOW_D     = TI_MOM[:, names_MOM.index('SLOW_D')]
        FILTER.MACD       = TI_MOM[:, names_MOM.index('MACD')]
        FILTER.MACD_S     = TI_MOM[:, names_MOM.index('MACD_S')]
        FILTER.AROON_DOWN = TI_MOM[:, names_MOM.index('AROON_DOWN')]
        FILTER.AROON_UP   = TI_MOM[:, names_MOM.index('AROON_UP')]
        FILTER.CCI0       = TI_MOM[:, names_MOM.index('CCI0')]
        FILTER.CCI1       = TI_MOM[:, names_MOM.index('CCI1')]
        FILTER.CCI2       = TI_MOM[:, names_MOM.index('CCI2')]
        FILTER.CCI3       = TI_MOM[:, names_MOM.index('CCI3')]
        
        FILTER.RSI_all   = np.stack([FILTER.RSI0  , FILTER.RSI1  , FILTER.RSI2  , FILTER.RSI3]).astype(np.float32)  # Stacks all RSI horizons into one Numba-friendly matrix.
        FILTER.WILLR_all = np.stack([FILTER.WILLR0, FILTER.WILLR1, FILTER.WILLR2, FILTER.WILLR3]).astype(np.float32)  # Stacks all Williams %R horizons into one Numba-friendly matrix.
        
        ma_series = [FILTER.EMA0  , FILTER.EMA1  , FILTER.EMA2  , FILTER.EMA3, \
                     FILTER.SMA0  , FILTER.SMA1  , FILTER.SMA2  , FILTER.SMA3, \
                     FILTER.DEMA  , FILTER.TEMA  , FILTER.KAMA  , FILTER.WMA , \
                     FILTER.TRIMA , FILTER.T3 ]
                     
        vol_series = [FILTER.AD_OSC, FILTER.AD   , FILTER.OBV   , FILTER.NATR, \
                      FILTER.TRANGE, FILTER.BB_UP, FILTER.BB_MID, FILTER.BB_LOW ]
                          
        mom_series = [FILTER.CCI0      , FILTER.CCI1   , FILTER.CCI2, FILTER.CCI3  , \
                      FILTER.ADX       , FILTER.ADXR   , FILTER.MFI , FILTER.DX    , \
                      FILTER.SLOW_K    , FILTER.SLOW_D , FILTER.MACD, FILTER.MACD_S, \
                      FILTER.AROON_DOWN, FILTER.AROON_UP]
                          
        FILTER.vol_matrix = np.stack(vol_series).astype(np.float32)  # Stacks volatility and volume indicators for the master filter.
        FILTER.mom_matrix = np.stack(mom_series).astype(np.float32)  # Stacks momentum indicators for the master filter.
                              
        FILTER.ma_matrix = np.stack(ma_series).astype(np.float32)  # Stores moving averages as (n_series, n_time) for Numba filters.
        print('FILTER initialized')

    Close     = FILTER.Close
    Volume    = FILTER.Volume
    AVGPRICE  = FILTER.AVGPRICE
    
    vol_series = [FILTER.AD_OSC, FILTER.AD   , FILTER.OBV   , FILTER.NATR, \
                  FILTER.TRANGE, FILTER.BB_UP, FILTER.BB_MID, FILTER.BB_LOW ]
                      
    mom_series = [FILTER.CCI0      , FILTER.CCI1   , FILTER.CCI2, FILTER.CCI3  , \
                  FILTER.ADX       , FILTER.ADXR   , FILTER.MFI , FILTER.DX    , \
                  FILTER.SLOW_K    , FILTER.SLOW_D , FILTER.MACD, FILTER.MACD_S, \
                  FILTER.AROON_DOWN, FILTER.AROON_UP]
                      
#    FILTER.vol_matrix = np.stack(vol_series).astype(np.float32)
#    FILTER.mom_matrix = np.stack(mom_series).astype(np.float32)

    if online: idx = len(Close)-1 # Uses the newest available observation when operating in online mode.
#    if idx % 100 == 0: print(idx)
    '''
    import NUMBA_FILTER
    if raw != 0.5: raw = NUMBA_FILTER.FILTER_RW (idx, raw,last, FILTER.WILLR_all, FILTER.RSI_all, delta=0.00, dir = FILTER.dir)
    if raw != 0.5: raw = NUMBA_FILTER.FILTER_MA (idx, raw,last, Close, AVGPRICE, FILTER.ma_matrix, delta=0.00, dir = FILTER.dir)
    if raw != 0.5: raw = FILTER_VOL(idx ,raw,last, Close, AVGPRICE, Volume, vol_series, delta=0.00, dir = FILTER.dir)
    if raw != 0.5: raw = FILTER_MOM(idx, raw,last, Close, AVGPRICE, Volume, mom_series, delta=0.00, dir = FILTER.dir)
    '''
    is_trn_5 = 1 if (FILTER.dir == 'TRN_DATA_5' or FILTER.dir == 'TRN_DATA_5_org') else 0
    if raw != 0.5: raw = MASTER_STRATEGY_FILTER(idx, raw, last, AVGPRICE, Close, Volume,  # Applies the combined strategy filter only to non-neutral model outputs.
                            FILTER.WILLR_all , FILTER.RSI_all, FILTER.ma_matrix,
                            FILTER.vol_matrix, FILTER.mom_matrix, delta=0.01, is_trn_5=is_trn_5)
    
    return np.round(raw, 5)  # Returns the final filtered probability with stable output precision.
##################################################################################
