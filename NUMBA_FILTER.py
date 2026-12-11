from numba import njit
import numpy as np
##################################################################################
@njit
def FILTER_RW(idx, SIGNAL,LAST, WILLR_all, RSI_all, delta=0.0, dir = 'TRN_DATA_15'):
    dir = 'TRN_DATA_15'
    batch   = 5  # Uses the previous five observations for local mean, volatility, and slope checks.
    BUY     = 0
    SEL     = 0
    HLD     = 0
    R_HIGH  =  70
    R_LOW   =  30
    W_HIGH  = -20
    W_LOW   = -80
    R_std  , W_std   = 0.200, 0.200
    R_slope, W_slope = 0.010, 0.010

    
 #   if dir == 'TRN_DATA_15'  : max_STD, min_STD = 7.0, 0.10
    if dir == 'TRN_DATA_5' or dir == 'TRN_DATA_5_org' or  dir == 'TRN_DATA_5_lead_1':
        R_std  , W_std   = 0.050, 0.050
        R_slope, W_slope = 0.010, 0.010
    if dir == 'TRN_DATA_5_15' or dir == 'TRN_DATA_5_15_org' or dir == 'TRN_DATA_5_15_lead_1':
        R_std  , W_std   = 0.100, 0.100
        R_slope, W_slope = 0.005, 0.005
    if dir == 'TRN_DATA_15' or dir == 'TRN_DATA_15_org' or dir == 'TRN_DATA_15_lead_1':
        R_std  , W_std   = 0.200, 0.200
        R_slope, W_slope = 0.010, 0.010

    num_rsi = RSI_all.shape[0]
    for i in range(num_rsi):
        if idx < batch: continue  # Skips filtering until the required rolling history is available.
        rsi = RSI_all[i]
        mean = np.mean(rsi[idx-batch:idx])  # Computes the recent RSI reference level from historical values only.
        std  = np.std (rsi[idx-batch:idx])  # Measures local RSI dispersion over the same rolling window.
        prev   = rsi[idx-1]
        cur    = rsi[idx]
        slope  = cur - prev  # Measures the most recent oscillator direction.

        if SIGNAL > 0.5 and LAST < 0.5 and cur > R_HIGH: HLD += 1  # Vetoes a short-to-long reversal when RSI is already overbought.
        if SIGNAL < 0.5 and LAST > 0.5 and cur < R_LOW : HLD += 1  # Vetoes a long-to-short reversal when RSI is already oversold.
        if abs(cur - mean) < R_std * std or abs(slope) < R_slope: HLD += 1  # Adds a hold vote when RSI is locally indecisive or nearly flat.
        
        if prev > mean - std and cur < mean - std and slope < 0: BUY += 1  # Adds a contrarian buy vote when RSI breaks below its local lower band.
        if prev < mean + std and cur > mean + std and slope > 0: SEL += 1  # Adds a contrarian sell vote when RSI breaks above its local upper band.
        
    num_willr = WILLR_all.shape[0]
    for i in range(num_willr):
        if idx < batch: continue
        willr = WILLR_all[i]
        mean = np.mean(willr[idx-batch:idx])
        std  = np.std (willr[idx-batch:idx])
        prev   = willr[idx-1]
        cur    = willr[idx]
        slope  = cur - prev  # Measures the most recent oscillator direction.

        if SIGNAL > 0.5 and LAST < 0.5 and cur < W_LOW : HLD += 1
        if SIGNAL < 0.5 and LAST > 0.5 and cur > W_HIGH: HLD += 1
        if abs(cur - mean) < W_std * std or abs(slope) < W_slope: HLD += 1  # Adds a hold vote when Williams %R lacks meaningful displacement or slope.
        
        if prev > mean - std and cur < mean - std and slope < 0: BUY += 1  # Adds a contrarian buy vote when RSI breaks below its local lower band.
        if prev < mean + std and cur > mean + std and slope > 0: SEL += 1  # Adds a contrarian sell vote when RSI breaks above its local upper band.

    HLD += int(BUY > 2 and SEL > 2)*2  # Strongly penalizes contradictory buy and sell evidence.
#    output_line = 'FILTER_RW (HLD 2)\t' + str(int(HLD)) + '\t(SIGNAL): ' + str(int(SIGNAL*10))
#    print(output_line)
    if HLD >= 2: return 0.5  # Returns the neutral signal when enough veto conditions are triggered.
    else: return min(1.0, max(0.0, SIGNAL + (BUY - SEL) * delta))  # Otherwise adjusts the signal and clips it to the probability range.
##################################################################################
@njit
def FILTER_MA(idx, SIGNAL,LAST, Close, AVGPRICE, ma_matrix, delta=0.0, dir = 'TRN_DATA_15'):
    dir      = 'TRN_DATA_15'
    BUY      = 0
    SEL      = 0
    HLD      = 0
    global_U = 0
    global_D = 0
    max_STD  = 7.00
    min_STD  = 0.10
    if dir == 'TRN_DATA_15'   or dir == 'TRN_DATA_15_org'  : max_STD, min_STD = 7.0, 0.10
    if dir == 'TRN_DATA_5_15' or dir == 'TRN_DATA_5_15_org': max_STD, min_STD = 7.0, 0.10
    if dir == 'TRN_DATA_5'    or dir == 'TRN_DATA_5_org'   : max_STD, min_STD = 3.5, 0.05

    price_now  = Close[idx]  # Uses the current close as the active price reference.
    price_prev = Close[idx - 1]

    n_ma = ma_matrix.shape[0]
    for i in range(n_ma):
        ma = ma_matrix[i]
        ma_now  = ma[idx]
        ma_prev = ma[idx - 1]
        ma_2ago = ma[idx - 2]
        ma_3ago = ma[idx - 3]

        slope_now    = ma_now - ma_prev  # Measures the latest moving-average direction.
        acceleration = ma_now - ma_2ago  # Measures short-horizon movement of the moving average.
        deviation    = abs(price_now - ma_now)  # Measures absolute price distance from the current moving average.
        std          = np.std (ma[idx - 5:idx])

        crossed_above = price_prev < ma_prev and price_now > ma_now
        crossed_below = price_prev > ma_prev and price_now < ma_now
        U_consistent  = ma_3ago < ma_2ago < ma_prev < ma_now  # Detects a strictly rising four-point moving-average sequence.
        D_consistent  = ma_3ago > ma_2ago > ma_prev > ma_now  # Detects a strictly falling four-point moving-average sequence.
        
        global_U += int(U_consistent)
        global_D += int(D_consistent)
        
        HLD += int(deviation > max_STD * std)
        HLD += int(deviation < min_STD * std)
        BUY += int(crossed_above and slope_now > 0 and acceleration > 0 and U_consistent)  # Adds a buy vote for a confirmed upward moving-average crossover.
        SEL += int(crossed_below and slope_now < 0 and acceleration < 0 and D_consistent)  # Adds a sell vote for a confirmed downward moving-average crossover.

    BUY += int(global_U >= 6)
    SEL += int(global_D >= 6)
    HLD += int(global_U > 1 and global_D > 1)  # Adds a hold vote when moving averages disagree on trend direction.
    
    if SIGNAL > 0.5 and (global_D - global_U) > 1: HLD += 1
    if SIGNAL < 0.5 and (global_U - global_D) > 1: HLD += 1
    HLD += int(BUY > 2 and SEL > 2)*2  # Strongly penalizes contradictory buy and sell evidence.
    
#    output_line = 'FILTER_MA (HLD 4)\t' + str(int(HLD )) + '\t(SIGNAL): ' + str(int(SIGNAL*10))
#    print(output_line)
    if HLD >= 4: return 0.5  # Neutralizes the signal when the moving-average veto score is high.
    else: return min(1.0, max(0.0, SIGNAL + (BUY - SEL) * delta))  # Otherwise adjusts the signal and clips it to the probability range.
##################################################################################
