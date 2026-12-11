style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def _safe_div(numerator, denominator, eps=1e-8):  # Performs division while masking near-zero denominators to prevent unstable values.
    import numpy  as np
    denominator = denominator.astype(np.float64, copy=False)
    denominator = denominator.where(denominator.abs() > eps)  # Replaces near-zero denominators with missing values before division.
    return numerator / denominator
##################################################################################
def _linear_range(values, low, high):  # Maps a bounded indicator range linearly into [-1, 1].
    if high <= low: raise ValueError('high must be greater than low')
    return (2.0 * (values - low) / (high - low) - 1.0).clip(-1.0, 1.0)
##################################################################################
def _softsign(values, scale=2.0):  # Compresses unbounded values smoothly into a finite signed range.
    if scale <= 0.0: raise ValueError('scale must be positive')
    return values / (scale + values.abs())
##################################################################################
def _rolling_robust_softsign(values, window, scale=2.0, eps=1e-8):  # Applies rolling median/MAD standardization followed by softsign compression.
    import numpy  as np
    import pandas as pd
    min_periods = min(window, max(16, window // 8))
    values      = values.astype(np.float64, copy=False).replace([np.inf, -np.inf], np.nan)
    median      = values.rolling(window, min_periods=min_periods).median()  # Uses the rolling median as a robust local center.
    deviation   = (values - median).abs()
    mad         = deviation.rolling(window, min_periods=min_periods).median()  # Uses rolling median absolute deviation as a robust local scale estimate.
    scale_floor = median.abs().mul(1e-6).clip(lower=eps)
    robust_std  = pd.concat([1.4826 * mad, scale_floor], axis=1).max(axis=1)  # Converts MAD to a robust standard-deviation estimate with a numerical floor.
    z_score     = (values - median) / robust_std
    return _softsign(z_score, scale=scale)
##################################################################################
def _positive_regime(values, window, scale=2.0):  # Log-compresses non-negative features before robust rolling normalization.
    import numpy  as np
    values = np.log1p(values.clip(lower=0.0))
    return _rolling_robust_softsign(values, window=window, scale=scale)
##################################################################################
def _log_ratio(numerator, denominator):
    import numpy  as np
    ratio = _safe_div(numerator, denominator)
    return np.log(ratio.where(ratio > 0.0))
##################################################################################
def _atr_distance(value, reference, atr, scale=2.0):  # Expresses price distance from a reference level in ATR units.
    return _softsign(_safe_div(value - reference, atr), scale=scale)
##################################################################################
def _validate_source(df, BASE_COLS, window):  # Validates the required OHLCV columns and minimum normalization window.
    missing = [col for col in BASE_COLS if col not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    if window < 2: raise ValueError('WIN must be at least 2')
##################################################################################
def _calculate_raw_indicators(source, MA_PERIODS):  # Computes the unnormalized TA-Lib indicator set from OHLCV data.
    import numpy  as np
    import pandas as pd
    import talib
    raw = pd.DataFrame(index=source.index)
    o   = source['Open'].to_numpy(dtype=np.float64)
    h   = source['High'].to_numpy(dtype=np.float64)
    l   = source['Low'].to_numpy(dtype=np.float64)
    c   = source['Close'].to_numpy(dtype=np.float64)
    v   = source['Volume'].to_numpy(dtype=np.float64)
    wcl = (h + l + 2.0 * c) / 4.0  # Uses weighted close as the reference price for technical indicators.

    macd, macd_signal, macd_hist = talib.MACD(wcl, fastperiod=12, slowperiod=26, signalperiod=9)  # Computes MACD with the standard 12/26/9 parameterization.
    raw['MACD']          = macd
    raw['MACD_S']        = macd_signal
    raw['MACD_H']        = macd_hist
    raw['ADX_14']        = talib.ADX     (h, l, c, timeperiod=14)
    raw['PLUS_DI_14']    = talib.PLUS_DI (h, l, c, timeperiod=14)
    raw['MINUS_DI_14']   = talib.MINUS_DI(h, l, c, timeperiod=14)
    raw['PLUS_DM_14']    = talib.PLUS_DM (h, l,    timeperiod=14)
    raw['MINUS_DM_14']   = talib.MINUS_DM(h, l,    timeperiod=14)

    aroon_down, aroon_up = talib.AROON(h, l, timeperiod=14)
    raw['AROON_D_14']    = aroon_down
    raw['AROON_U_14']    = aroon_up
    raw['SAR']           = talib.SAR(h, l, acceleration=0.02, maximum=0.2)

    stoch_k, stoch_d     = talib.STOCH(h, l, c, fastk_period=14, slowk_period=3, slowk_matype=0,
                                      slowd_period=3, slowd_matype=0)
    raw['STOCH_K_14']    = stoch_k
    raw['STOCH_D_14']    = stoch_d
    raw['WILLR_14']      = talib.WILLR(h, l, c, timeperiod=14)
    raw['RSI_14']        = talib.RSI(wcl, timeperiod=14)
    raw['MFI_14']        = talib.MFI(h, l, c, v, timeperiod=14)

    raw['OBV']           = talib.OBV(wcl, v)
    raw['AD']            = talib.AD(h, l, c, v)
    raw['ADOSC_3_10']    = talib.ADOSC(h, l, c, v, fastperiod=3, slowperiod=10)

    raw['BOP']           = talib.BOP(o, h, l, c)
    raw['TRANGE']        = talib.TRANGE(h, l, c)
    raw['ATR_14']        = talib.ATR(h, l, c, timeperiod=14)
    raw['NATR_14']       = talib.NATR(h, l, c, timeperiod=14)

    bb_upper, bb_middle, bb_lower = talib.BBANDS(wcl, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
    raw['BB_U']          = bb_upper
    raw['BB_M']          = bb_middle
    raw['BB_L']          = bb_lower

    raw['HT_TRENDLINE']  = talib.HT_TRENDLINE(wcl)
    raw['HT_DCPERIOD']   = talib.HT_DCPERIOD(wcl)
    raw['HT_DCPHASE']    = talib.HT_DCPHASE(wcl)

    inphase, quadrature  = talib.HT_PHASOR(wcl)
    sine, leadsine       = talib.HT_SINE(wcl)
    raw['HT_inphase']    = inphase
    raw['HT_quadrature'] = quadrature
    raw['HT_sine']       = sine
    raw['HT_leadsine']   = leadsine
    raw['HT_TRENDMODE']  = talib.HT_TRENDMODE(wcl)

    for period in MA_PERIODS:  # Generates multiple moving-average families for each configured lookback period.
        raw[f'EMA_{period}']  = talib.EMA(wcl, timeperiod=period)
        raw[f'SMA_{period}']  = talib.SMA(wcl, timeperiod=period)
        raw[f'WMA_{period}']  = talib.WMA(wcl, timeperiod=period)
        raw[f'KAMA_{period}'] = talib.KAMA(wcl, timeperiod=period)
        raw[f'DEMA_{period}'] = talib.DEMA(wcl, timeperiod=period)
        raw[f'TEMA_{period}'] = talib.TEMA(wcl, timeperiod=period)

    return raw
##################################################################################
def _normalize_ta_indicators(source, MA_PERIODS, raw, window):  # Transforms raw technical indicators into bounded and scale-independent model features.
    import numpy  as np
    import pandas as pd
    features   = pd.DataFrame(index=source.index)
    close      = source['Close'].astype(np.float64)
    volume     = source['Volume'].astype(np.float64)
    atr        = raw['ATR_14']
    volume_ref = volume.rolling(window, min_periods=1).mean()

    for col in ['MACD', 'MACD_S', 'MACD_H']:
        features[col] = _softsign(_safe_div(raw[col], atr), scale=2.0)  # Normalizes MACD-family values by ATR before bounded compression.

    bounded_100 = ['ADX_14', 'PLUS_DI_14', 'MINUS_DI_14', 'AROON_D_14', 'AROON_U_14',
                   'STOCH_K_14', 'STOCH_D_14', 'RSI_14', 'MFI_14']
    for col in bounded_100: features[col] = _linear_range(raw[col], 0.0, 100.0)  # Maps naturally bounded 0-100 oscillators directly into [-1, 1].

    features['WILLR_14']      = _linear_range(raw['WILLR_14'], -100.0, 0.0)
    features['PLUS_DM_14']    = _rolling_robust_softsign(_safe_div(raw['PLUS_DM_14'] , atr), window)
    features['MINUS_DM_14']   = _rolling_robust_softsign(_safe_div(raw['MINUS_DM_14'], atr), window)
    features['SAR']           = _atr_distance(close, raw['SAR'], atr, scale=2.0)

    features['OBV']           = _softsign(_safe_div(raw['OBV'].diff(), volume_ref), scale=1.0)
    features['AD']            = _softsign(_safe_div(raw['AD'].diff() , volume_ref), scale=1.0)
    features['ADOSC_3_10']    = _softsign(_safe_div(raw['ADOSC_3_10'], volume_ref), scale=1.0)

    features['BOP']           = raw['BOP'].clip(-1.0, 1.0)
    features['TRANGE']        = _positive_regime(_safe_div(raw['TRANGE'], close), window)
    features['ATR_14']        = _positive_regime(_safe_div(atr, close), window)
    features['NATR_14']       = _positive_regime(raw['NATR_14'], window)

    features['BB_U']          = _atr_distance(close, raw['BB_U'], atr, scale=2.0)
    features['BB_M']          = _atr_distance(close, raw['BB_M'], atr, scale=2.0)
    features['BB_L']          = _atr_distance(close, raw['BB_L'], atr, scale=2.0)

    features['HT_TRENDLINE']  = _atr_distance(close, raw['HT_TRENDLINE'], atr, scale=2.0)
    features['HT_DCPERIOD']   = _linear_range(raw['HT_DCPERIOD'], 6.0, 50.0)
    features['HT_inphase']    = _softsign(_safe_div(raw['HT_inphase'], atr), scale=2.0)
    features['HT_quadrature'] = _softsign(_safe_div(raw['HT_quadrature'], atr), scale=2.0)
    features['HT_sine']       = raw['HT_sine'].clip(-1.0, 1.0)
    features['HT_leadsine']   = raw['HT_leadsine'].clip(-1.0, 1.0)
    features['HT_TRENDMODE']  = _linear_range(raw['HT_TRENDMODE'], 0.0, 1.0)

    phase_radians = np.deg2rad(raw['HT_DCPHASE'] % 360.0)
    features['HT_DCPHASE_SIN'] = np.sin(phase_radians)
#    features['HT_DCPHASE_COS'] = np.cos(phase_radians)

    MA_KINDS  = ['EMA', 'SMA', 'WMA', 'KAMA', 'DEMA', 'TEMA']
    for period in MA_PERIODS:  # Generates multiple moving-average families for each configured lookback period.
        for kind in MA_KINDS:
            col = f'{kind}_{period}'
            features[col] = _atr_distance(close, raw[col], atr, scale=2.0)  # Represents moving averages as ATR-scaled distance from the current close.

    ratio_pairs = [(10, 20), (10, 50), (10, 100), (20, 50), (20, 100), (50, 100)]
    for fast, slow in ratio_pairs:
        ratio_col = f'EMA{fast}_{slow}'
        atr_col   = f'EMA{fast}_{slow}_ATR'
        features[ratio_col] = _rolling_robust_softsign(_log_ratio(raw[f'EMA_{fast}'], raw[f'EMA_{slow}']), window)
        features[atr_col]   = _softsign(_safe_div(raw[f'EMA_{fast}'] - raw[f'EMA_{slow}'], atr), scale=2.0)

    for period in MA_PERIODS:  # Generates multiple moving-average families for each configured lookback period.
        col = f'EMAC_{period}_ATR'
        features[col] = _softsign(_safe_div(close - raw[f'EMA_{period}'], atr), scale=2.0)

    return features.drop(columns=['DEMA_100', 'TEMA_100'], errors='ignore')
##################################################################################
def _calculate_market_features(source, atr, window):  # Builds candle-shape, order-flow, volume, trade-intensity, and VWAP-derived features.
    import numpy  as np
    import pandas as pd
    o      = source['Open'].astype(np.float64)
    h      = source['High'].astype(np.float64)
    l      = source['Low'].astype(np.float64)
    c      = source['Close'].astype(np.float64)
    v      = source['Volume'].astype(np.float64)
    rng    = h - l
    body   = c - o
    ret_oc = _safe_div(c, o) - 1.0
    raw    = {}

    raw['MKT_BODY_ABS']          = _safe_div(body.abs(), o)
    raw['MKT_BODY_SIGNED']       = _safe_div(body, o)
    raw['MKT_RANGE_PCT']         = _safe_div(rng, o)
    raw['MKT_BODY_TO_RANGE']     = _safe_div(body.abs(), rng)
    raw['MKT_CLOSE_LOCATION']    = _safe_div(c - l, rng)
    raw['MKT_UPPER_WICK_RATIO']  = _safe_div(h - np.maximum(o, c), rng)
    raw['MKT_LOWER_WICK_RATIO']  = _safe_div(np.minimum(o, c) - l, rng)
    raw['MKT_WICK_IMBALANCE']    = raw['MKT_LOWER_WICK_RATIO'] - raw['MKT_UPPER_WICK_RATIO']
    raw['MKT_CANDLE_EFFICIENCY'] = _safe_div(ret_oc.abs(), _safe_div(rng, o))

    if 'Quote_asset_volume' in source:
        quote_volume = source['Quote_asset_volume'].astype(np.float64)
        raw['MKT_QUOTE_VOLUME']          = quote_volume
        raw['MKT_QUOTE_PER_BASE_VOLUME'] = _safe_div(quote_volume, v)

    if 'Number_of_trades' in source:
        trades = source['Number_of_trades'].astype(np.float64)
        raw['MKT_NUMBER_OF_TRADES'] = trades
        raw['MKT_VOLUME_PER_TRADE'] = _safe_div(v, trades)
        if 'Quote_asset_volume' in source: raw['MKT_QUOTE_VOLUME_PER_TRADE'] = _safe_div(quote_volume, trades)

    if 'Taker_buy_base_volume' in source:
        taker_buy  = source['Taker_buy_base_volume'].astype(np.float64)
        taker_sell = v - taker_buy
        imbalance  = _safe_div(taker_buy - taker_sell, v)

        raw['MKT_TAKER_BUY_BASE_VOLUME']  = taker_buy
        raw['MKT_TAKER_SELL_BASE_VOLUME'] = taker_sell
        raw['MKT_TAKER_BUY_RATIO']        = _safe_div(taker_buy, v)
        raw['MKT_TAKER_SELL_RATIO']       = _safe_div(taker_sell, v)
        raw['MKT_TAKER_IMBALANCE']        = imbalance
        raw['MKT_TAKER_IMBALANCE_ABS']    = imbalance.abs()
        raw['MKT_TAKER_IMBALANCE_CHANGE'] = imbalance.diff()
        raw['MKT_TAKER_PRESSURE_S']       = imbalance.rolling(8).mean()
        raw['MKT_TAKER_PRESSURE_M']       = imbalance.rolling(16).mean()
        raw['MKT_TAKER_PRESSURE_L']       = imbalance.rolling(32).mean()
        raw['MKT_TAKER_PRESSURE_VOL']     = imbalance.rolling(32).std()
        raw['MKT_TAKER_PRESSURE_ACC']     = imbalance.diff().diff()
        raw['MKT_BUY_ABSORPTION']         = ((imbalance > 0.0) & (ret_oc <= 0.0)).astype(float)
        raw['MKT_SELL_ABSORPTION']        = ((imbalance < 0.0) & (ret_oc >= 0.0)).astype(float)
        raw['MKT_UP_ON_SELL_PRESSURE']    = ((ret_oc > 0.0) & (imbalance < 0.0)).astype(float)
        raw['MKT_DOWN_ON_BUY_PRESSURE']   = ((ret_oc < 0.0) & (imbalance > 0.0)).astype(float)

    if 'Taker_buy_quote_volume' in source and 'Quote_asset_volume' in source:
        taker_buy_quote  = source['Taker_buy_quote_volume'].astype(np.float64)
        taker_sell_quote = quote_volume - taker_buy_quote
        raw['MKT_TAKER_BUY_QUOTE_VOLUME']  = taker_buy_quote
        raw['MKT_TAKER_SELL_QUOTE_VOLUME'] = taker_sell_quote
        raw['MKT_TAKER_BUY_QUOTE_RATIO']   = _safe_div(taker_buy_quote, quote_volume)

    raw['MKT_VOLUME_RATIO_S'] = _safe_div(v, v.rolling(8).mean())
    raw['MKT_VOLUME_RATIO_M'] = _safe_div(v, v.rolling(16).mean())
    raw['MKT_VOLUME_RATIO_L'] = _safe_div(v, v.rolling(32).mean())
    raw['MKT_VOLUME_ACCEL']   = _safe_div(v, v.shift(1)) - 1.0

    if 'Quote_asset_volume' in source:
        raw['MKT_QUOTE_VOLUME_RATIO_S'] = _safe_div(quote_volume, quote_volume.rolling(8).mean())
        raw['MKT_QUOTE_VOLUME_RATIO_M'] = _safe_div(quote_volume, quote_volume.rolling(16).mean())
        raw['MKT_QUOTE_VOLUME_RATIO_L'] = _safe_div(quote_volume, quote_volume.rolling(32).mean())
        raw['MKT_QUOTE_VOLUME_ACCEL']   = _safe_div(quote_volume, quote_volume.shift(1)) - 1.0

    if 'Number_of_trades' in source:
        raw['MKT_TRADE_INTENSITY_S'] = _safe_div(trades, trades.rolling(8).mean())
        raw['MKT_TRADE_INTENSITY_M'] = _safe_div(trades, trades.rolling(16).mean())
        raw['MKT_TRADE_INTENSITY_L'] = _safe_div(trades, trades.rolling(32).mean())
        raw['MKT_TRADE_COUNT_ACCEL'] = _safe_div(trades, trades.shift(1)) - 1.0

    if 'Quote_asset_volume' in source:
        candle_vwap  = _safe_div(quote_volume, v)  # Derives candle VWAP from quote volume divided by base volume.
        rolling_vwap_s = _safe_div(quote_volume.rolling(8).sum(), v.rolling(8).sum())
        rolling_vwap_m = _safe_div(quote_volume.rolling(16).sum(), v.rolling(16).sum())
        rolling_vwap_l = _safe_div(quote_volume.rolling(32).sum(), v.rolling(32).sum())

        raw['MKT_CANDLE_VWAP_DEV']     = _safe_div(c, candle_vwap) - 1.0
        raw['MKT_ROLL_VWAP_DEV_S']     = _safe_div(c, rolling_vwap_s) - 1.0
        raw['MKT_ROLL_VWAP_DEV_M']     = _safe_div(c, rolling_vwap_m) - 1.0
        raw['MKT_ROLL_VWAP_DEV_L']     = _safe_div(c, rolling_vwap_l) - 1.0
        raw['MKT_RET_CC']              = _safe_div(c, c.shift(1)) - 1.0
        raw['MKT_GAP_OC']              = _safe_div(o, c.shift(1)) - 1.0
        raw['MKT_HIGH_LOW_ATR']        = _safe_div(rng, atr)
        raw['MKT_CLOSE_TO_HIGH']       = _safe_div(h - c, rng)
        raw['MKT_CLOSE_TO_LOW']        = _safe_div(c - l, rng)
        raw['MKT_VOLUME_PRICE_CONFIRM'] = np.sign(body) * _safe_div(v, v.rolling(16).mean())
        raw['MKT_RANGE_EXPANSION']     = _safe_div(rng, rng.rolling(16).mean())

    unit_cols = {
        'MKT_BODY_TO_RANGE', 'MKT_CLOSE_LOCATION', 'MKT_UPPER_WICK_RATIO', 'MKT_LOWER_WICK_RATIO',
        'MKT_CANDLE_EFFICIENCY', 'MKT_TAKER_BUY_RATIO', 'MKT_TAKER_SELL_RATIO',
        'MKT_TAKER_BUY_QUOTE_RATIO', 'MKT_BUY_ABSORPTION', 'MKT_SELL_ABSORPTION',
        'MKT_UP_ON_SELL_PRESSURE', 'MKT_DOWN_ON_BUY_PRESSURE', 'MKT_CLOSE_TO_HIGH', 'MKT_CLOSE_TO_LOW',
    }
    signed_unit_cols = {
        'MKT_WICK_IMBALANCE', 'MKT_TAKER_IMBALANCE', 'MKT_TAKER_PRESSURE_S',
        'MKT_TAKER_PRESSURE_M', 'MKT_TAKER_PRESSURE_L',
    }
    positive_cols = {
        'MKT_BODY_ABS', 'MKT_RANGE_PCT', 'MKT_QUOTE_VOLUME', 'MKT_QUOTE_PER_BASE_VOLUME',
        'MKT_NUMBER_OF_TRADES', 'MKT_VOLUME_PER_TRADE', 'MKT_QUOTE_VOLUME_PER_TRADE',
        'MKT_TAKER_BUY_BASE_VOLUME', 'MKT_TAKER_SELL_BASE_VOLUME', 'MKT_TAKER_IMBALANCE_ABS',
        'MKT_TAKER_PRESSURE_VOL', 'MKT_TAKER_BUY_QUOTE_VOLUME', 'MKT_TAKER_SELL_QUOTE_VOLUME',
        'MKT_VOLUME_RATIO_S', 'MKT_VOLUME_RATIO_M', 'MKT_VOLUME_RATIO_L',
        'MKT_QUOTE_VOLUME_RATIO_S', 'MKT_QUOTE_VOLUME_RATIO_M', 'MKT_QUOTE_VOLUME_RATIO_L',
        'MKT_TRADE_INTENSITY_S', 'MKT_TRADE_INTENSITY_M', 'MKT_TRADE_INTENSITY_L',
        'MKT_HIGH_LOW_ATR', 'MKT_RANGE_EXPANSION',
    }

    features = pd.DataFrame(index=source.index)
    for col, values in raw.items():  # Routes each market feature through a normalization method appropriate to its natural range.
        values = values.replace([np.inf, -np.inf], np.nan)
        if   col in unit_cols:        features[col] = _linear_range(values, 0.0, 1.0)  # Maps naturally bounded [0,1] market features into [-1,1].
        elif col in signed_unit_cols: features[col] = values.clip(-1.0, 1.0)
        elif col in positive_cols:    features[col] = _positive_regime(values, window)  # Log-compresses and robustly normalizes positive-only market variables.
        else:                         features[col] = _rolling_robust_softsign(values, window)

    return features
##################################################################################
def _normalize_optional_columns(source, used_cols, window):  # Normalizes additional aggregate-trade columns that are not part of the fixed feature set.
    import pandas as pd
    optional = pd.DataFrame(index=source.index)
    for col in source.columns:
        if col in used_cols or not col.startswith('Agg_'): continue
        values = pd.to_numeric(source[col], errors='coerce')
        optional[col] = _rolling_robust_softsign(values, window)
    return optional
##################################################################################
def _finalize_output(source, BASE_COLS, ta_features, market_features, optional_features):  # Combines all features, removes invalid values, and enforces the final [-1,1] range.
    import numpy  as np
    import pandas as pd
    output       = pd.concat([source[BASE_COLS], ta_features, market_features, optional_features], axis=1)
    feature_cols = [col for col in output.columns if col not in BASE_COLS]

    output[feature_cols] = output[feature_cols].replace([np.inf, -np.inf], np.nan)
    output[feature_cols] = output[feature_cols].fillna(0.0).astype(np.float32)  # Replaces unavailable warm-up values with zero and stores features as float32.
    output[feature_cols] = output[feature_cols].clip(-1.0, 1.0)  # Enforces the bounded feature range used by downstream models.

    values = output[feature_cols].to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(values).all(): raise ValueError('Non-finite normalized values remain')
    if values.size and (values.min() < -1.0 or values.max() > 1.0): raise ValueError('Feature range check failed')

    return output.round(4)
##################################################################################
def CALC_TI(DATA_FILE = 'DATA_TIME.csv', TI_FILE = 'TI.csv', WIN=512):
    import pandas as pd
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom CALC_TI function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    console.print(Text(f'\t Reading {DATA_FILE}...', style=style3))

    MA_PERIODS = [10, 20, 50, 100]  # Defines the moving-average horizons used across all MA families.
    BASE_COLS  = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    
    source = pd.read_csv(DATA_FILE, sep='\t')
    _validate_source(source, BASE_COLS, WIN)



    raw_indicators    = _calculate_raw_indicators(source, MA_PERIODS)  # Computes raw technical-analysis indicators before normalization.
    ta_features       = _normalize_ta_indicators (source, MA_PERIODS, raw_indicators, WIN)  # Normalizes the technical-indicator feature group.
    market_features   = _calculate_market_features(source, raw_indicators['ATR_14'], WIN)
    used_cols         = set(BASE_COLS) | {'Quote_asset_volume', 'Number_of_trades',
                                         'Taker_buy_base_volume', 'Taker_buy_quote_volume'}
    optional_features = _normalize_optional_columns(source, used_cols, WIN)
    output            = _finalize_output(source, BASE_COLS, ta_features, market_features, optional_features)  # Produces the final aligned feature table ready for model input.

    feature_cols = [col for col in output.columns if col not in BASE_COLS]
    feature_min  = output[feature_cols].min().min()
    feature_max  = output[feature_cols].max().max()

    console.print(Text(f'\t Feature range: [{feature_min:.4f}, {feature_max:.4f}]', style=style3))
    console.print(Text(f'\t Writing {len(output)} rows and {len(feature_cols)} features to {TI_FILE}...', style=style3))
    output.to_csv(TI_FILE, sep='\t', index=False, float_format='%.4f')
    
    return output
##################################################################################
